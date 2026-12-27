"""Stereo frames and ground truth from a running Unreal level."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import cosysairsim as airsim
import msgpackrpc.error
import numpy as np

from ..vision.camera import get_parallel_stereo_views
from ..world.fires import BurningScene, Wind
from ..world.layout import SCORCH_BLOCK_M
from ..world.models import flame_model
from .clock import read_clock
from .config import LEFT_CAMERA, RIGHT_CAMERA, VEHICLE_NAME, StereoCameraConfig
from .fire_mask import fire_ids
from .labels import Labeller, Labels
from .frames import enu_to_ned, look_at_quaternion, yaw_quaternion

SPAWN_PREFIX = "LustraFire"
# The smoke model leans the right way for this wind, and is stretched for others.
SMOKE_MODEL_WIND_MS = 4.0
GROUND_PROBE_HEIGHT_M = 60.0
CAMERA_POSITION_TOLERANCE_M = 0.05
# The haze in build_level.py: its density of 0.004 leaves 2 % of the contrast at this distance, and halves every 50 m upwards.
LEVEL_VISIBILITY_M = 14100.0
HAZE_HALVING_M = 50.0


class SimulatorError(RuntimeError):
    """The simulator can't be reached or isn't set up the way Lustra needs."""


@dataclass
class StereoFrame:
    left_bgr: np.ndarray
    right_bgr: np.ndarray
    # Distance along the optical axis, inf where there is no surface in range.
    left_depth_m: np.ndarray
    # Index of the fire per pixel, -1 where there is none (see lustra.sim.fire_mask).
    left_fire_ids: np.ndarray
    # Unreal's time, which says what the flames looked like. None if the level has no clock (see lustra.sim.clock);
    # the labels then use the flames' average shape.
    time_s: Optional[float]
    # Where the left camera was.
    left_eye: np.ndarray
    left_target: np.ndarray
    up: np.ndarray


class UnrealSim:
    def __init__(self, camera: StereoCameraConfig, wind: Wind = Wind(4.0, 270.0), host: str = "127.0.0.1", port: int = 41451):
        self.camera = camera
        self.host = host
        self.port = port
        self.client = None
        self.ground_down_m = 0.0
        self.set_wind(wind)
        # (kind, cell) -> Unreal's name, for everything lustra has put in the level
        self._spawned: Dict[Tuple[str, Tuple[int, int]], str] = {}
        self._light_names: Dict[str, str] = {}
        # What of the last scene is standing in the level by now.
        self.shown = BurningScene({}, {}, {})

    def set_wind(self, wind: Wind) -> None:
        """The wind for smoke that is shown from now on."""
        self.wind_speed_ms = float(wind.speed_10m_ms)
        self.wind_toward_rad = wind.toward_rad

    def set_light(self, sun_height_deg: float, sun_from_deg: float, visibility_m: float, ground_m: float) -> None:
        """Move the sun (height above the horizon, compass direction) and set how far one can see near ground of that height."""
        up, compass = math.radians(sun_height_deg), math.radians(sun_from_deg)
        shine = (-math.sin(compass) * math.cos(up), -math.cos(compass) * math.cos(up), -math.sin(up))
        self._place("DirectionalLight", (0.0, 0.0, 10.0), look_at_quaternion((0.0, 0.0, 0.0), shine))
        # The haze thins out upwards, halving every 50 m, so raising it makes the air below hazier.
        thicker = LEVEL_VISIBILITY_M / visibility_m
        self._place("ExponentialHeightFog", (0.0, 0.0, ground_m + HAZE_HALVING_M * math.log2(thicker)), (0.0, 0.0, 0.0, 1.0))

    def reset_light(self) -> None:
        """The level's own light, as build_level.py sets it."""
        self.set_light(50.0, 210.0, LEVEL_VISIBILITY_M, 0.0)

    def _place(self, kind: str, position, orientation) -> None:
        if kind not in self._light_names:
            names = self.client.simListSceneObjects(f"{kind}.*")
            if len(names) != 1:
                raise SimulatorError(f"Expected one {kind} in the level, found {names}")
            self._light_names[kind] = names[0]
        pose = airsim.Pose(airsim.Vector3r(*enu_to_ned(position, self.ground_down_m)), airsim.Quaternionr(*orientation))
        if not self.client.simSetObjectPose(self._light_names[kind], pose, True):
            raise SimulatorError(f"Unreal could not move {self._light_names[kind]}. Build the level again.")

    @property
    def smoke_lean(self) -> float:
        return self.wind_speed_ms / SMOKE_MODEL_WIND_MS

    def label(self, labeller: Labeller, frame: StereoFrame) -> Labels:
        """Training labels for the left picture of a frame, taken since the level last changed."""
        return labeller.label(frame, self.shown, self.camera.focal_px, self.camera.max_depth_m, self.wind_toward_rad, self.smoke_lean)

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

    def show(self, scene: BurningScene, time_limit_s: float = 0.5) -> None:
        """Make the level's flames, smoke and burnt ground match the scene.

        Each change is a call to Unreal, so a large change is spread over
        several calls of this method. Flames come first.
        """
        deadline = time.monotonic() + time_limit_s
        for (kind, cell), name in list(self._spawned.items()):
            wanted = getattr(scene, kind)
            # A line of flames moves on with the burnt ground behind it, while everything else stays where it is.
            if cell not in wanted or (cell[-1] in ("line", "line2") and wanted[cell] != getattr(self.shown, kind)[cell]):
                if time.monotonic() > deadline:
                    return
                self.client.simDestroyObject(name)
                del self._spawned[kind, cell]
                del getattr(self.shown, kind)[cell]

        for cell, block in scene.flames.items():
            if time.monotonic() > deadline:
                return
            if ("flames", cell) not in self._spawned:
                model, lengthen, stretch = flame_model(block)
                # Unreal's scale is north, east, up as the model lies before it is turned.
                self._spawn("flames", cell, model.name, block.position, block.yaw_rad, (1.0, lengthen, stretch))
                self.shown.flames[cell] = block
        for cell, position in scene.smoke.items():
            if time.monotonic() > deadline:
                return
            if ("smoke", cell) not in self._spawned:
                self._spawn("smoke", cell, "SM_LustraSmoke", position, self.wind_toward_rad, (1.0, self.smoke_lean, 1.0))
                self.shown.smoke[cell] = position
        for cell, block in scene.scorched.items():
            if time.monotonic() > deadline:
                return
            if ("scorched", cell) not in self._spawned:
                along, across = (size / SCORCH_BLOCK_M for size in block.size_m)
                # Unreal scales the decal along its own axes: down, east and north before it is turned.
                self._spawn("scorched", cell, "BP_LustraScorch", block.position, block.yaw_rad, (1.0, along, across))
                self.shown.scorched[cell] = block

    def _spawn(self, kind: str, cell, asset: str, position, yaw_rad: float, scale) -> None:
        name = self.client.simSpawnObject(
            f"{SPAWN_PREFIX}_{kind}_{'_'.join(map(str, cell))}_",
            asset,
            airsim.Pose(
                airsim.Vector3r(*enu_to_ned(position, self.ground_down_m)),
                airsim.Quaternionr(*yaw_quaternion(yaw_rad)),
            ),
            airsim.Vector3r(*scale),
            False,
            asset.startswith("BP_"),
        )
        if not name:
            raise SimulatorError(
                f"Unreal could not spawn '{asset}'. Is it in the project? "
                "unreal_project/Scripts/build_level.py makes it."
            )
        self._spawned[kind, cell] = name

    def clear_fires(self) -> None:
        """Remove fires, including those left by an earlier run of the pipeline."""
        for name in self.client.simListSceneObjects(f"{SPAWN_PREFIX}_.*"):
            self.client.simDestroyObject(name)
        self._spawned.clear()
        self.shown = BurningScene({}, {}, {})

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
        left, right, depth = self.client.simGetImages(
            [
                airsim.ImageRequest(LEFT_CAMERA, airsim.ImageType.Scene, False, False),
                airsim.ImageRequest(RIGHT_CAMERA, airsim.ImageType.Scene, False, False),
                airsim.ImageRequest(LEFT_CAMERA, airsim.ImageType.DepthPlanar, True, False),
            ],
            VEHICLE_NAME,
        )
        for response, width in ((left, self.camera.width), (right, self.camera.width), (depth, self.camera.depth_width)):
            if (response.width, response.height) != (width, self.camera.height):
                raise SimulatorError(
                    f"Unreal returned a {response.width}x{response.height} image, expected "
                    f"{width}x{self.camera.height}. Was it started with Lustra's settings.json?"
                )
        looking_down = np.allclose(eye[:2], target[:2])
        up = np.array([0.0, 1.0, 0.0] if looking_down else [0.0, 0.0, 1.0])
        left_eye, right_eye, left_target, _ = get_parallel_stereo_views(eye, target, up, self.camera.baseline_m)
        self._check_camera_positions(left_eye, right_eye, left, right)

        strip_px = self.camera.clock_strip_px
        wide_depth_m = airsim.get_pfm_array(depth)
        time_s = read_clock(wide_depth_m[:, :strip_px])
        raw_depth_m = wide_depth_m[:, strip_px:-strip_px]
        depth_m = np.where(raw_depth_m < self.camera.max_depth_m, raw_depth_m, np.inf).astype(np.float32)
        return StereoFrame(
            left_bgr=_rgb_image(left)[:, :, ::-1].copy(),
            right_bgr=_rgb_image(right)[:, :, ::-1].copy(),
            left_depth_m=depth_m,
            left_fire_ids=fire_ids(
                self.shown.flames.values(), np.minimum(raw_depth_m, self.camera.max_depth_m), left_eye, left_target, up,
                self.camera.focal_px, time_s
            ),
            time_s=time_s, left_eye=left_eye, left_target=left_target, up=up,
        )

    def _check_camera_positions(self, left_eye, right_eye, left, right) -> None:
        """A wrong baseline or a camera that didn't move would silently skew every range."""
        for name, expected, response in (("left", left_eye, left), ("right", right_eye, right)):
            expected_ned = np.array(enu_to_ned(expected, self.ground_down_m))
            actual_ned = np.array(list(response.camera_position))
            if np.linalg.norm(expected_ned - actual_ned) > CAMERA_POSITION_TOLERANCE_M:
                raise SimulatorError(
                    f"The {name} camera is at {actual_ned.round(2)}, expected {expected_ned.round(2)} "
                    "(north, east, down). Was Unreal started with Lustra's settings.json?"
                )


def _rgb_image(response) -> np.ndarray:
    return np.frombuffer(response.image_data_uint8, dtype=np.uint8).reshape(response.height, response.width, 3)
