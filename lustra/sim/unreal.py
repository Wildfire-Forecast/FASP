"""Stereo frames and ground truth from a running Unreal level."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Sequence

import cosysairsim as airsim
import msgpackrpc.error
import numpy as np

from ..vision.camera import get_parallel_stereo_views
from ..world.layout import FLAME_ASSET, Flame
from .config import LEFT_CAMERA, RIGHT_CAMERA, VEHICLE_NAME, StereoCameraConfig
from .frames import enu_to_ned, look_at_quaternion, yaw_quaternion

# The plugin numbers the level's own objects from 0 upwards and doesn't check
# for clashes, so fires get IDs far above any realistic object count.
FIRST_FIRE_SEGMENTATION_ID = 2_000_000
SPAWN_PREFIX = "LustraFire"
GROUND_PROBE_HEIGHT_M = 60.0
CAMERA_POSITION_TOLERANCE_M = 0.05


class SimulatorError(RuntimeError):
    """The simulator can't be reached or isn't set up the way Lustra needs."""


@dataclass
class StereoFrame:
    left_bgr: np.ndarray
    right_bgr: np.ndarray
    # Distance along the optical axis, inf where there is no surface in range.
    left_depth_m: np.ndarray
    # Fire id (see UnrealSim.add_flames) per pixel, -1 where there is no fire.
    left_fire_ids: np.ndarray


class UnrealSim:
    def __init__(self, camera: StereoCameraConfig, host: str = "127.0.0.1", port: int = 41451):
        self.camera = camera
        self.host = host
        self.port = port
        self.client = None
        self.ground_down_m = 0.0
        self._color_map = airsim.VehicleClient.simGetSegmentationColorMap()
        self._fire_colors: Dict[int, int] = {}
        self._flames_spawned = 0

    def connect(self) -> None:
        # The timeout covers one call; the first capture compiles shaders.
        client = airsim.VehicleClient(ip=self.host, port=self.port, timeout_value=120)
        try:
            client.confirmConnection()
        except (msgpackrpc.error.TransportError, msgpackrpc.error.TimeoutError) as exc:
            raise SimulatorError(
                f"No simulator at {self.host}:{self.port}. Start the Unreal level first "
                "(see unreal_project/README.md)."
            ) from exc
        self.client = client
        self.clear_fires()
        self.ground_down_m = self._measure_ground()

    def _measure_ground(self) -> float:
        """Plugin-frame z of the ground at the world origin, from a downward depth image."""
        self.ground_down_m = 0.0
        above, origin = (0.0, 0.0, GROUND_PROBE_HEIGHT_M), (0.0, 0.0, 0.0)
        # The plugin's first image of each type after the level starts is garbage.
        self.capture(above, origin)
        depth = self.capture(above, origin).left_depth_m
        cy, cx = depth.shape[0] // 2, depth.shape[1] // 2
        below = float(np.median(depth[cy - 5:cy + 6, cx - 5:cx + 6]))
        if not np.isfinite(below):
            raise SimulatorError("No ground found below the level's Player Start.")
        return below - GROUND_PROBE_HEIGHT_M

    def add_flames(self, fire_index: int, flames: Sequence[Flame]) -> int:
        """Add flames to a fire, starting it if it's new, and return its segmentation id."""
        # The trailing separator keeps fire 1's pattern from matching fire 10.
        prefix = f"{SPAWN_PREFIX}_{fire_index}_"
        for flame in flames:
            name = self.client.simSpawnObject(
                f"{prefix}{self._flames_spawned}",
                FLAME_ASSET,
                airsim.Pose(
                    airsim.Vector3r(*enu_to_ned(flame.position, self.ground_down_m)),
                    airsim.Quaternionr(*yaw_quaternion(flame.yaw_rad)),
                ),
                airsim.Vector3r(flame.scale, flame.scale, flame.scale),
            )
            if not name:
                raise SimulatorError(
                    f"Unreal could not spawn '{FLAME_ASSET}'. Is it in the project? "
                    "unreal_project/Scripts/build_level.py imports it."
                )
            self._flames_spawned += 1
        fire_id = FIRST_FIRE_SEGMENTATION_ID + fire_index
        # The plugin names segmentation objects <mesh>_<component>_<object>_<number>.
        # Spell out the start: the mesh name itself contains "LustraFire_0_".
        pattern = f"{FLAME_ASSET}_[0-9]+_{prefix}.*"
        if flames and not self.client.simSetSegmentationObjectID(pattern, fire_id, True):
            raise SimulatorError(f"Unreal has no segmentation objects matching {pattern}")
        self._fire_colors[fire_id] = _pack_rgb(self._color_map[fire_id])
        return fire_id

    def clear_fires(self) -> None:
        """Remove fires, including those left by an earlier run of the pipeline."""
        for name in self.client.simListSceneObjects(f"{SPAWN_PREFIX}_.*"):
            self.client.simDestroyObject(name)
        self._fire_colors.clear()

    def capture(self, eye, target) -> StereoFrame:
        """Move the camera rig to eye (midpoint of the stereo pair) and take one frame."""
        eye = np.asarray(eye, dtype=np.float64)
        target = np.asarray(target, dtype=np.float64)
        self.client.simSetVehiclePose(
            airsim.Pose(
                airsim.Vector3r(*enu_to_ned(eye, self.ground_down_m)),
                airsim.Quaternionr(*look_at_quaternion(eye, target)),
            ),
            True,
            VEHICLE_NAME,
        )
        left, right, depth, segmentation = self.client.simGetImages(
            [
                airsim.ImageRequest(LEFT_CAMERA, airsim.ImageType.Scene, False, False),
                airsim.ImageRequest(RIGHT_CAMERA, airsim.ImageType.Scene, False, False),
                airsim.ImageRequest(LEFT_CAMERA, airsim.ImageType.DepthPlanar, True, False),
                airsim.ImageRequest(LEFT_CAMERA, airsim.ImageType.Segmentation, False, False),
            ],
            VEHICLE_NAME,
        )
        for response in (left, right, depth, segmentation):
            if (response.width, response.height) != (self.camera.width, self.camera.height):
                raise SimulatorError(
                    f"Unreal returned a {response.width}x{response.height} image, expected "
                    f"{self.camera.width}x{self.camera.height}. Was it started with Lustra's settings.json?"
                )
        self._check_camera_positions(eye, target, left, right)

        depth_m = airsim.get_pfm_array(depth)
        depth_m = np.where(depth_m < self.camera.max_depth_m, depth_m, np.inf).astype(np.float32)
        return StereoFrame(
            left_bgr=_rgb_image(left)[:, :, ::-1].copy(),
            right_bgr=_rgb_image(right)[:, :, ::-1].copy(),
            left_depth_m=depth_m,
            left_fire_ids=self._decode_fire_ids(_rgb_image(segmentation)),
        )

    def _check_camera_positions(self, eye, target, left, right) -> None:
        """A wrong baseline or a camera that didn't move would silently skew every range."""
        looking_down = np.allclose(eye[:2], target[:2])
        up = np.array([0.0, 1.0, 0.0] if looking_down else [0.0, 0.0, 1.0])
        left_eye, right_eye, _, _ = get_parallel_stereo_views(eye, target, up, self.camera.baseline_m)
        for name, expected, response in (("left", left_eye, left), ("right", right_eye, right)):
            expected_ned = np.array(enu_to_ned(expected, self.ground_down_m))
            actual_ned = np.array(list(response.camera_position))
            if np.linalg.norm(expected_ned - actual_ned) > CAMERA_POSITION_TOLERANCE_M:
                raise SimulatorError(
                    f"The {name} camera is at {actual_ned.round(2)}, expected {expected_ned.round(2)} "
                    "(north, east, down). Was Unreal started with Lustra's settings.json?"
                )

    def _decode_fire_ids(self, segmentation_rgb: np.ndarray) -> np.ndarray:
        packed = _pack_rgb(segmentation_rgb)
        fire_ids = np.full(packed.shape, -1, dtype=np.int32)
        for fire_id, color in self._fire_colors.items():
            fire_ids[packed == color] = fire_id
        return fire_ids


def _rgb_image(response) -> np.ndarray:
    return np.frombuffer(response.image_data_uint8, dtype=np.uint8).reshape(response.height, response.width, 3)


def _pack_rgb(rgb) -> np.ndarray:
    rgb = np.asarray(rgb, dtype=np.int32)
    return (rgb[..., 0] << 16) | (rgb[..., 1] << 8) | rgb[..., 2]
