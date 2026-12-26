"""Check a running Unreal level end to end, without the GUI or YOLO.

    python -m lustra.sim.check [--host ADDRESS]

Looks at each fire from three distances, compares Unreal's depth and
segmentation with where the fires were placed, measures the stereo error, and
saves the images to captured_images/sim_check.
"""

from __future__ import annotations

import argparse
import os
import random
import sys
import time

import cv2
import numpy as np

from ..accuracy.ground_truth import FIRE_SPAWN_SPECS
from ..config import get_project_paths
from ..vision.camera import get_parallel_stereo_views
from ..vision.geometry import get_camera_basis
from ..vision.stereo import StereoProcessor
from ..world.layout import fire_layout
from . import SimulatorError, StereoCameraConfig, UnrealSim

MIN_FIRE_PIXELS = 200
VIEW_DISTANCES_M = (30.0, 45.0, 60.0)
WORLD_UP = np.array([0.0, 0.0, 1.0])


def world_points(depth_m, camera: StereoCameraConfig, eye, target) -> np.ndarray:
    """World position of every pixel's surface."""
    forward, right, up = get_camera_basis(eye, target, WORLD_UP)
    f = (camera.width / 2.0) / np.tan(np.deg2rad(camera.fov_deg) / 2.0)
    v, u = np.mgrid[0:camera.height, 0:camera.width] + 0.5
    x = (u - camera.width / 2.0) / f
    y = (v - camera.height / 2.0) / f
    rays = x[..., None] * right - y[..., None] * up + forward
    return eye + rays * depth_m[..., None]


def run_check(host: str, port: int, output_dir: str) -> bool:
    camera = StereoCameraConfig()
    sim = UnrealSim(camera, host=host, port=port)
    sim.connect()
    print(f"Ground is {sim.ground_down_m:.2f} m below the Player Start.")
    rng = random.Random(0)
    started = time.perf_counter()
    fire_ids = [
        sim.add_flames(i, fire_layout(s.center_xy, s.radius_m, s.flame_count, s.max_scale, rng))
        for i, s in enumerate(FIRE_SPAWN_SPECS)
    ]
    flame_count = sum(s.flame_count for s in FIRE_SPAWN_SPECS)
    print(f"Spawning a flame takes {(time.perf_counter() - started) / flame_count * 1000:.0f} ms.")
    os.makedirs(output_dir, exist_ok=True)
    f = (camera.width / 2.0) / np.tan(np.deg2rad(camera.fov_deg) / 2.0)
    stereo = StereoProcessor(f, camera.baseline_m)
    all_ok = True
    frame_times = []

    for spec, fire_id in zip(FIRE_SPAWN_SPECS, fire_ids):
        center = np.array([*spec.center_xy, 0.0])
        for distance in VIEW_DISTANCES_M:
            # From the south-west, 35 degrees above the horizon.
            eye = center + distance * np.array([-0.579, -0.579, 0.574])
            started = time.perf_counter()
            frame = sim.capture(eye, center)
            frame_times.append(time.perf_counter() - started)

            left_eye, _, left_target, _ = get_parallel_stereo_views(eye, center, WORLD_UP, camera.baseline_m)
            fire = (frame.left_fire_ids == fire_id) & np.isfinite(frame.left_depth_m)
            pixels = int(fire.sum())
            if pixels < MIN_FIRE_PIXELS:
                ok, detail = False, f"only {pixels} fire pixels"
            else:
                points = world_points(frame.left_depth_m, camera, left_eye, left_target)[fire]
                offsets = np.hypot(*(points[:, :2] - center[:2]).T)
                farthest = float(np.percentile(offsets, 99))
                ok = farthest <= spec.radius_m + 0.5 and points[:, 2].min() > -0.5
                _, stereo_depth, _, _, _ = stereo.compute_depth_and_visuals(frame.left_bgr, frame.right_bgr)
                error = np.abs(stereo_depth - frame.left_depth_m)[fire]
                error = error[np.isfinite(error)]
                stereo_text = f"{np.median(error):.2f} m" if error.size else "no match"
                detail = (
                    f"{pixels} fire pixels, flames reach {farthest:.1f} m from the centre "
                    f"(limit {spec.radius_m:.1f}), median stereo error {stereo_text}"
                )
            # The camera looks down on ground that stretches to the horizon.
            holes = float(np.isinf(frame.left_depth_m[camera.height // 2:]).mean())
            if holes > 0:
                ok, detail = False, f"{detail}, but {holes:.1%} of the ground is missing"
            all_ok &= ok
            print(f"{'PASS' if ok else 'FAIL'}  {spec.name} from {distance:.0f} m: {detail}")

            overlay = frame.left_bgr.copy()
            overlay[frame.left_fire_ids == fire_id] = (255, 0, 255)
            cv2.imwrite(
                os.path.join(output_dir, f"{spec.name}_{distance:.0f}m.png"),
                np.hstack([frame.left_bgr, frame.right_bgr, overlay]),
            )

    sim.clear_fires()
    print(f"Median capture time: {np.median(frame_times) * 1000:.0f} ms. Images: {output_dir}")
    print("All checks passed." if all_ok else "Some checks FAILED.")
    return all_ok


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=41451)
    args = parser.parse_args()
    try:
        passed = run_check(args.host, args.port, os.path.join(get_project_paths().captured_images_dir, "sim_check"))
    except SimulatorError as exc:
        sys.exit(f"FAIL  {exc}")
    sys.exit(0 if passed else 1)
