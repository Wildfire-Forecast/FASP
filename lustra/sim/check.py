"""Check a running Unreal level end to end, without the GUI or YOLO.

    python -m lustra.sim.check [--host ADDRESS]

Compares Unreal's ground with the map, looks at a two-minute-old fire from
several sides, compares the fire labels with the flames in the picture, measures
the stereo error and how fast large fires can be shown, and saves the images to
captured_images/sim_check.
"""

from __future__ import annotations

import argparse
import dataclasses
import os
import sys
import time

import cv2
import numpy as np

from ..accuracy.ground_truth import FIRE_SPAWN_SPECS, FireSpawnSpec
from ..config import get_project_paths
from ..vision.camera import get_parallel_stereo_views
from ..vision.geometry import get_camera_basis
from ..vision.stereo import StereoProcessor
from ..world.fires import BurningScene, Fires, Wind
from ..world.terrain import Terrain, load_izmir
from . import SimulatorError, StereoCameraConfig, UnrealSim
from .fire_mask import MIN_OPACITY, visible_flames
from .labels import FUELS, MIN_SMOKE_OPACITY, Labeller, Labels

MIN_FIRE_PIXELS = 200
VIEW_DISTANCES_M = (60.0, 100.0, 150.0)
FIRE_AGE_S = 120.0
SPEED_TEST_AGES_S = (900.0, 1800.0, 3600.0)
GROUND_CHECKS_XY = ((0.0, 0.0), (1200.0, -700.0), (-900.0, 300.0), (600.0, 1500.0), (-1500.0, -1500.0))
# From and to (east, north), and height above the ground
VILLAGE_VIEWS = (((1400.0, 1220.0), (1480.0, 1330.0), 70.0), ((1480.0, 1300.0), (1481.0, 1300.0), 90.0))
GRASS_FIRE_XY, GRASS_FIRE_AGE_S = (1010.0, -450.0), 160.0
WORLD_UP = np.array([0.0, 0.0, 1.0])


def world_points(depth_m, camera: StereoCameraConfig, eye, target, up=WORLD_UP) -> np.ndarray:
    """World position of every pixel's surface."""
    forward, right, true_up = get_camera_basis(eye, target, up)
    f = (camera.width / 2.0) / np.tan(np.deg2rad(camera.fov_deg) / 2.0)
    v, u = np.mgrid[0:camera.height, 0:camera.width] + 0.5
    x = (u - camera.width / 2.0) / f
    y = (v - camera.height / 2.0) / f
    rays = x[..., None] * right - y[..., None] * true_up + forward
    return eye + rays * depth_m[..., None]


def looks_like_flame(bgr: np.ndarray) -> np.ndarray:
    """Pixels with the colours of flames, which nothing else in the level has."""
    blue, green, red = (bgr[..., i].astype(int) for i in range(3))
    return (red > 170) & (red - blue > 90) & (red - green > 15)


def check_ground(sim: UnrealSim, terrain: Terrain, output_dir: str) -> bool:
    """Compare Unreal's ground with the map's, looking down at places spread over it."""
    all_ok, views = True, []
    for i, (x, y) in enumerate(GROUND_CHECKS_XY):
        ground = terrain.height(x, y)
        eye, target = np.array([x, y, ground + 80.0]), np.array([x, y, ground])
        frame = sim.capture(eye, target)
        north = np.array([0.0, 1.0, 0.0])
        left_eye, _, left_target, _ = get_parallel_stereo_views(eye, target, north, sim.camera.baseline_m)
        points = world_points(frame.left_depth_m, sim.camera, left_eye, left_target, north)
        above = points[..., 2] - terrain.height(points[..., 0], points[..., 1])
        found = np.isfinite(above)
        on_ground = float((np.abs(above[found]) < 0.3).mean()) if found.any() else 0.0
        below = float((above[found] < -0.5).mean()) if found.any() else 1.0
        # Trees hide much of the ground, but nothing may lie below it.
        ok = found.all() and on_ground > 0.03 and below < 0.001
        all_ok &= ok
        print(f"{'PASS' if ok else 'FAIL'}  ground at ({x:.0f}, {y:.0f}): {on_ground:.0%} of the view is bare ground at "
              f"the right height, {below:.1%} is below it, plants up to {np.percentile(above[found], 99.9):.0f} m")
        # A level view as well, to see whether the forest looks right.
        across = sim.capture(np.array([x, y, ground + 45.0]), np.array([x + 150.0, y, ground + 10.0]))
        views.append(np.vstack([frame.left_bgr, across.left_bgr]))
    cv2.imwrite(os.path.join(output_dir, "ground.jpg"), np.hstack(views))
    return all_ok


def overlap(a: np.ndarray, b: np.ndarray) -> float:
    return float((a & b).sum()) / max(int((a | b).sum()), 1)


def best_moment(sim: UnrealSim, frame, burning) -> str:
    """Whether the flames in the picture are those of the clock's time, or of a moment before or after."""
    if frame.time_s is None:
        return "NO CLOCK in the depth image"
    depth = np.minimum(frame.left_depth_m, sim.camera.max_depth_m)

    def opacity(time_s):
        return visible_flames(sim.shown.flames.values(), depth, frame.left_eye, frame.left_target, frame.up,
                              sim.camera.focal_px, time_s)[0]

    now, average = opacity(frame.time_s), opacity(None)
    cuts = (0.05, 0.1, 0.15, 0.2, 0.3)
    fits, average_fits = ([overlap(o >= c, burning) for c in cuts] for o in (now, average))
    shifts = np.arange(-5, 6) * 0.04
    moments = [overlap(opacity(frame.time_s + s) >= MIN_OPACITY, burning) for s in shifts]
    return (f"overlap with the picture {overlap(now >= MIN_OPACITY, burning):.0%}, best {max(moments):.0%} at {shifts[int(np.argmax(moments))]:+.2f} s; "
            f"by least opacity " + ", ".join(f"{c}: {a:.0%}" for c, a in zip(cuts, fits))
            + "; with average shapes " + ", ".join(f"{a:.0%}" for a in average_fits))


FUEL_BGR = np.array([(0, 0, 0), (90, 220, 230), (60, 160, 60), (30, 80, 20), (40, 70, 130), (150, 170, 200), (60, 60, 220)], np.uint8)


def draw_labels(picture: np.ndarray, labels: Labels) -> np.ndarray:
    """The picture, then fuel (grass yellow, shrub light green, pine dark green, litter brown, bare grey, houses and paved roads red), dry (orange)
    and burnt (blue), and on the right flames (pink) and smoke (white)."""
    ground, fire = picture // 2, picture // 2
    ground[labels.dry] = (0, 140, 255)
    ground[labels.burnt] = (200, 60, 0)
    fire[labels.smoke] = 255
    fire[labels.flames] = (255, 0, 255)
    return np.vstack([picture, FUEL_BGR[labels.fuel], ground, fire])


def brightness(picture: np.ndarray) -> np.ndarray:
    # Blurred, because the plants move in the wind.
    return cv2.GaussianBlur(picture, (0, 0), 3).astype(float).mean(axis=2)


def check_labels(sim: UnrealSim, labeller: Labeller, scene, eyes, target, output_dir: str) -> bool:
    """Compare the burnt and smoke labels with what burnt ground and smoke change in the picture, each on its own.

    With flames in the picture this can't be measured, because they flicker and light up everything near them.
    """
    def pictures(wait_s, **without):
        sim.show(dataclasses.replace(scene, **without), time_limit_s=600.0)
        time.sleep(wait_s)
        frames = [sim.capture(eye, target) for eye in eyes]
        return frames, [sim.label(labeller, frame) for frame in frames]

    before, _ = pictures(1.0, flames={}, smoke={}, scorched={})
    if any(frame.time_s is None for frame in before):
        print("FAIL  labels: no clock in the depth image")
        return False
    burnt, burnt_labels = pictures(1.0, flames={}, smoke={})
    smoky, smoke_labels = pictures(5.0, flames={})
    all_ok = True
    for i in range(len(eyes)):
        old, black, grey = (brightness(frames[i].left_bgr) for frames in (before, burnt, smoky))
        fuel = burnt_labels[i].fuel
        plants = (fuel == FUELS.index("pine")) | (fuel == FUELS.index("shrub"))
        # Shadows are too dark to see a change in.
        lit = old > 30
        darker = black < 0.65 * old
        on_ground, on_plants = (overlap(burnt_labels[i].burnt & lit & part, darker & lit & part) for part in (~plants, plants))
        smoke_brightness = np.percentile(grey, 98)
        clear = black < smoke_brightness - 40
        opacity = (grey - black) / np.maximum(smoke_brightness - black, 1.0)
        in_smoke = overlap(smoke_labels[i].smoke & clear, (opacity >= MIN_SMOKE_OPACITY) & clear)
        ok = min(on_ground, on_plants, in_smoke) > 0.5
        all_ok &= ok
        fuels = ", ".join(f"{name} {(fuel == n).mean():.0%}" for n, name in enumerate(FUELS) if n)
        print(f"{'PASS' if ok else 'FAIL'}  labels {i + 1}: overlap with the picture: smoke {in_smoke:.0%}, burnt ground {on_ground:.0%}, "
              f"burnt plants {on_plants:.0%}; burnt {burnt_labels[i].burnt.mean():.0%} of the view, dry {burnt_labels[i].dry.mean():.0%}; {fuels}")
    cv2.imwrite(os.path.join(output_dir, "burnt.jpg"), np.vstack([
        np.hstack([f.left_bgr for f in before]), np.hstack([f.left_bgr for f in burnt]),
        np.hstack([draw_labels(f.left_bgr, l)[2 * len(f.left_bgr):3 * len(f.left_bgr)] for f, l in zip(burnt, burnt_labels)])]))
    return all_ok


def check_places(sim: UnrealSim, labeller: Labeller, terrain: Terrain, output_dir: str) -> bool:
    """Look at houses and roads, and at a fire that spreads through open grass."""
    def view(start, end, height_m):
        return np.array([*start, terrain.height(*end) + height_m]), np.array([*end, terrain.height(*end)])

    all_ok, columns = True, []
    sim.show(BurningScene({}, {}, {}), time_limit_s=600.0)
    time.sleep(1.0)
    for start, end, height_m in VILLAGE_VIEWS:
        frame = sim.capture(*view(start, end, height_m))
        labels = sim.label(labeller, frame)
        columns.append((frame, labels))
        built = float((labels.fuel == FUELS.index("built")).mean())
        ok = built > 0.01 and not labels.flames.any()
        all_ok &= ok
        print(f"{'PASS' if ok else 'FAIL'}  houses and roads: {built:.0%} of the view, "
              f"{looks_like_flame(frame.left_bgr).mean():.1%} of it has the colour of flames")

    fires = Fires.spreading([FireSpawnSpec("grass", GRASS_FIRE_XY, 6.0)], terrain, Wind(4.0, 270.0))
    scene = dataclasses.replace(fires.scene(GRASS_FIRE_AGE_S, GRASS_FIRE_XY, 500.0, 0.0), smoke={})
    for picture_number, (aside, height_m) in enumerate(((60.0, 40.0), (70.0, 90.0))):
        look = view((GRASS_FIRE_XY[0] - aside, GRASS_FIRE_XY[1]), GRASS_FIRE_XY, height_m)
        # Sunlit straw has the colour of flames too, so only count what the flames change.
        sim.show(dataclasses.replace(scene, flames={}), time_limit_s=600.0)
        time.sleep(1.0)
        without = sim.capture(*look).left_bgr
        sim.show(scene, time_limit_s=600.0)
        time.sleep(1.0)
        frame = sim.capture(*look)
        labels = sim.label(labeller, frame)
        columns.append((frame, labels))
        changed = np.abs(np.subtract(*(cv2.GaussianBlur(p, (0, 0), 1).astype(int) for p in (frame.left_bgr, without)))).max(axis=2) > 25
        match = overlap(labels.flames, looks_like_flame(frame.left_bgr) & changed)
        ok = match > 0.5
        all_ok &= ok
        print(f"{'PASS' if ok else 'FAIL'}  grass fire {picture_number + 1}: {sum(b.line_m is not None for b in scene.flames.values())} pieces of a line, "
              f"flame labels overlap with the picture {match:.0%}")
    cv2.imwrite(os.path.join(output_dir, "places.jpg"), np.hstack([draw_labels(f.left_bgr, l) for f, l in columns]))
    return all_ok


def measure_speed(sim: UnrealSim, terrain: Terrain, fires: Fires, output_dir: str) -> None:
    """Fly 45 m above the downwind edge of fires that have burned for a long time."""
    views = []
    for age_s in SPEED_TEST_AGES_S:
        east_most = max((point for fire in fires.truth(age_s) for ring in fire.outlines for point in ring),
                        key=lambda point: point[0])
        x, y = float(east_most[0]) - 60.0, float(east_most[1])
        eye = np.array([x, y, terrain.height(x, y) + 45.0])
        target = np.array([x + 60.0, y, terrain.height(x + 60.0, y)])
        # The same ranges as the app uses.
        scene = fires.scene(age_s, eye[:2], sim.camera.max_depth_m, 3 * sim.camera.max_depth_m)
        started = time.perf_counter()
        sim.show(scene, time_limit_s=600.0)
        shown_s = time.perf_counter() - started
        sim.capture(eye, target)
        times = []
        for _ in range(10):
            started = time.perf_counter()
            frame = sim.capture(eye, target)
            times.append(time.perf_counter() - started)
        print(f"INFO  after {age_s / 60:.0f} min: {len(scene.flames)} flame, {len(scene.smoke)} smoke and "
              f"{len(scene.scorched)} burnt blocks in range, shown in {shown_s:.1f} s, "
              f"then {np.median(times) * 1000:.0f} ms per stereo frame")
        views.append(frame.left_bgr)
    cv2.imwrite(os.path.join(output_dir, "large_fires.jpg"), np.hstack(views))


def run_check(host: str, port: int, output_dir: str) -> bool:
    camera, wind, terrain = StereoCameraConfig(), Wind(4.0, 270.0), load_izmir()
    sim = UnrealSim(camera, wind, host=host, port=port)
    sim.connect()
    os.makedirs(output_dir, exist_ok=True)
    print(f"Ground is {sim.ground_down_m:.2f} m below the Player Start.")
    all_ok = check_ground(sim, terrain, output_dir)

    fires = Fires.spreading(FIRE_SPAWN_SPECS, terrain, wind)
    center = np.array(fires.truth(FIRE_AGE_S)[0].center_xy)
    scene = fires.scene(FIRE_AGE_S, center, camera.max_depth_m, camera.max_depth_m)
    # The labels don't take smoke into account, so compare them with the flames before adding it.
    clear_scene = dataclasses.replace(scene, smoke={})
    count = len(clear_scene.flames) + len(clear_scene.scorched)
    started = time.perf_counter()
    sim.show(clear_scene, time_limit_s=600.0)
    print(f"Lighting one block takes {(time.perf_counter() - started) / count * 1000:.0f} ms ({count} blocks).")
    time.sleep(1.0)

    stereo = StereoProcessor((camera.width / 2.0) / np.tan(np.deg2rad(camera.fov_deg) / 2.0), camera.baseline_m)
    target = np.array([*center, terrain.height(*center)])
    frame_times, views, eyes = [], [], []
    for distance in VIEW_DISTANCES_M:
        for name, direction in (("west", (-0.77, 0.0)), ("south", (0.0, -0.77))):
            # 40 degrees above the horizon.
            eye = target + distance * np.array([*direction, 0.64])
            started = time.perf_counter()
            frame = sim.capture(eye, target)
            frame_times.append(time.perf_counter() - started)

            labelled, burning = frame.left_fire_ids >= 0, looks_like_flame(frame.left_bgr)
            near_label = cv2.dilate(labelled.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
            stray = float((burning & ~near_label).sum()) / max(int(burning.sum()), 1)
            shown = float((labelled & burning).sum()) / max(int(labelled.sum()), 1)
            _, stereo_depth, _, _, _ = stereo.compute_depth_and_visuals(frame.left_bgr, frame.right_bgr)
            error = np.abs(stereo_depth - frame.left_depth_m)
            error = error[np.isfinite(error)]
            stereo_text = f"{np.median(error):.1f} m" if error.size else "no match"
            holes = float(np.isinf(frame.left_depth_m[camera.height // 2:]).mean())
            ok = labelled.sum() >= MIN_FIRE_PIXELS and stray < 0.1 and shown > 0.7 and holes == 0 and frame.time_s is not None
            all_ok &= ok
            print(f"{'PASS' if ok else 'FAIL'}  fire from {distance:.0f} m {name}: {int(labelled.sum())} fire pixels, "
                  f"{shown:.0%} of them look like flames, {stray:.0%} of the flames are outside the label, "
                  f"median stereo error {stereo_text}, {holes:.1%} of the ground is missing")
            print(f"      {best_moment(sim, frame, burning)}")

            overlay = frame.left_bgr.copy()
            overlay[labelled] = (255, 0, 255)
            cv2.imwrite(os.path.join(output_dir, f"fire_{distance:.0f}m_{name}.png"),
                        np.hstack([frame.left_bgr, frame.right_bgr, overlay]))
            views.append(overlay)
            eyes.append(eye)

    sim.show(scene, time_limit_s=600.0)
    time.sleep(5.0)
    smoky = [sim.capture(eye, target) for eye in eyes]
    cv2.imwrite(os.path.join(output_dir, "fires.jpg"), np.vstack([np.hstack([f.left_bgr for f in smoky]), np.hstack(views)]))
    labeller = Labeller(terrain)
    cv2.imwrite(os.path.join(output_dir, "labels.jpg"),
                np.hstack([draw_labels(f.left_bgr, sim.label(labeller, f)) for f in smoky]))
    all_ok &= check_labels(sim, labeller, scene, eyes, target, output_dir)
    all_ok &= check_places(sim, labeller, terrain, output_dir)

    measure_speed(sim, terrain, fires, output_dir)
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
