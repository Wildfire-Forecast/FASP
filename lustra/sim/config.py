"""Stereo camera setup, shared by the Python pipeline and Unreal.

The plugin reads its cameras from a settings.json file when the simulator
starts. Generating that file from the same dataclass the pipeline uses keeps
the two from drifting apart:

    python -m lustra.sim.config path/to/settings.json
"""

from __future__ import annotations

import json
import math
import sys
from dataclasses import dataclass

VEHICLE_NAME = "Lustra"
LEFT_CAMERA = "stereo_left"
RIGHT_CAMERA = "stereo_right"

SCENE, DEPTH_PLANAR = 0, 1


@dataclass(frozen=True)
class StereoCameraConfig:
    width: int = 640
    height: int = 640
    fov_deg: float = 60.0  # horizontal; equal to vertical because the image is square
    baseline_m: float = 0.30
    # Depth beyond this counts as "no surface": Unreal reports a huge finite
    # value for the sky.
    max_depth_m: float = 400.0
    # The depth image is this much wider on both sides, for the clock in it (see lustra.sim.clock).
    clock_strip_px: int = 8

    @property
    def focal_px(self) -> float:
        return self.width / 2.0 / math.tan(math.radians(self.fov_deg) / 2.0)

    @property
    def depth_width(self) -> int:
        return self.width + 2 * self.clock_strip_px


def airsim_settings(camera: StereoCameraConfig) -> dict:
    """settings.json content for a physics-free camera rig holding the stereo pair."""

    def capture(image_type: int) -> dict:
        settings = {
            "ImageType": image_type,
            "Width": camera.width,
            "Height": camera.height,
            "FOV_Degrees": camera.fov_deg,
        }
        if image_type == DEPTH_PLANAR:
            settings["Width"] = camera.depth_width
            settings["FOV_Degrees"] = math.degrees(2 * math.atan(camera.depth_width / 2 / camera.focal_px))
        if image_type == SCENE:
            # The camera teleports between frames, which would smear.
            settings["MotionBlurAmount"] = 0
        return settings

    def mounted(y_right_m: float) -> dict:
        return {
            "CaptureSettings": [capture(t) for t in (SCENE, DEPTH_PLANAR)],
            "X": 0.0, "Y": y_right_m, "Z": 0.0,
            "Pitch": 0.0, "Roll": 0.0, "Yaw": 0.0,
        }

    return {
        "SettingsVersion": 2.0,
        "SimMode": "ComputerVision",
        # Not used, and the level has a lot in it to label.
        "InitialInstanceSegmentation": False,
        "Vehicles": {
            VEHICLE_NAME: {
                "VehicleType": "ComputerVision",
                "AutoCreate": True,
                "Cameras": {
                    LEFT_CAMERA: mounted(-camera.baseline_m / 2.0),
                    RIGHT_CAMERA: mounted(camera.baseline_m / 2.0),
                },
            }
        },
    }


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: python -m lustra.sim.config OUTPUT_SETTINGS_JSON")
    with open(sys.argv[1], "w", encoding="ascii") as f:
        json.dump(airsim_settings(StereoCameraConfig()), f, indent=2)
    print(f"Wrote {sys.argv[1]}")
