"""Save pictures of the Unreal level with their labels, for training a segmentation model.

    python -m lustra.sim.dataset --pictures 2000

Run the same command again to go on after an interruption. Every scene has its
own fire, wind and age, and every picture its own view, sun and haze. The parts of
the map used for training, validation and testing don't overlap.

    pictures/train/000012.jpg          the picture
    labels/flames/train/000012.png     0 no, 1 yes; the same for smoke, burnt and dry
    labels/fuel/train/000012.png       a number from FUELS
    index.csv                          how each picture was made

In every label, 255 means "leave this pixel out": the ground behind flames and smoke
can't be seen, and ground outside the map has no known fuel.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import time
from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import numpy as np

from ..accuracy.ground_truth import FireSpawnSpec
from ..config import get_project_paths
from ..world.fires import IGNITION_RADIUS_M, BurningScene, Fires, FlameBlock, ScorchBlock, Wind
from ..world.layout import FLAME_LINE_M
from ..world.models import FLAME_MODELS
from ..world.terrain import FOREST, GRASS, ORIGIN_LAT, SHRUB, Terrain, load_izmir
from . import SimulatorError, StereoCameraConfig, UnrealSim
from .check import looks_like_flame
from .labels import FUELS, Labeller, Labels

IGNORE = 255
# West, east, south and north edge in metres. Between two areas lie 300 m that no picture shows from nearby.
# The houses are in the north, so the south-east is for validation: it is the one area without any.
AREAS = {"train": (-2000, 600, -2000, 2000), "val": (900, 2000, -2000, -150), "test": (900, 2000, 150, 2000)}
SPLITS = ("train", "val", "test", "train", "train", "train", "train")  # one per scene, repeating
PICTURES_PER_SCENE = 8

FLAME_RANGE_M, SMOKE_RANGE_M = 600.0, 1000.0
# Everything that burns around a view lies within this range, and so does all ground whose fuel can be made out.
LABEL_RANGE_M = 1500.0
# Up to this distance a picture may only show ground of its own area.
OWN_AREA_RANGE_M = 400.0
HEIGHTS_M = (35.0, 120.0)
LOOK_DOWN_DEG = (25.0, 88.0)
MAX_ASIDE_M = 180.0
VISIBILITIES_M = (1000.0, 20000.0)
MIN_SUN_DEG = 25.0  # lower, the forest is almost black, because the camera's exposure is fixed
MAX_TRIES = 30
# Of the flames in the label, at least this share must have the colours of flames in the picture. Behind smoke, two thirds can be too pale.
MIN_FLAMES_SEEN = 0.1
MIN_FLAME_PIXELS = 2000


@dataclass(frozen=True)
class SceneSpec:
    split: str
    wind: Wind
    age_s: float
    focus_xy: Tuple[float, float]
    scene: BurningScene
    spread_m: float = 250.0  # how far from the focus the camera may look, if not at a fire


def in_area(split: str, x, y, margin_m: float = 0.0):
    west, east, south, north = AREAS[split]
    return (x >= west + margin_m) & (x <= east - margin_m) & (y >= south + margin_m) & (y <= north - margin_m)


def make_scene(number: int, terrain: Terrain, seed: int) -> SceneSpec:
    """The same number and seed always give the same scene."""
    rng = np.random.default_rng([seed, number])
    split = SPLITS[number % len(SPLITS)]
    west, east, south, north = AREAS[split]
    if number % 8 == 2 and terrain.settlement is not None:
        # Red roofs, bright walls and roads without any fire, because a model could take them for one.
        middles = [tuple(map(float, b.corners.mean(axis=0))) for b in terrain.settlement.buildings]
        middles = [m for m in middles if in_area(split, *m, margin_m=150.0)]
        if middles:
            wind = Wind(float(rng.uniform(2.0, 8.0)), float(rng.uniform(0.0, 360.0)))
            return SceneSpec(split, wind, 0.0, middles[rng.integers(len(middles))], BurningScene({}, {}, {}), spread_m=40.0)
    for _ in range(MAX_TRIES):
        start = (float(rng.uniform(west + 200, east - 200)), float(rng.uniform(south + 200, north - 200)))
        wind = Wind(float(rng.uniform(2.0, 8.0)), float(rng.uniform(0.0, 360.0)))
        if number % 8 == 3:
            return SceneSpec(split, wind, 0.0, start, BurningScene({}, {}, {}))
        if terrain.cover_at(*start) not in (GRASS, SHRUB, FOREST):
            continue
        age_s = 60.0 * float(np.exp(rng.uniform(math.log(2.0), math.log(60.0))))
        fires = Fires.spreading([FireSpawnSpec("fire", start, IGNITION_RADIUS_M)], terrain, wind, seed=number)
        flames = fires.scene(age_s, start, 4000.0, 0.0).flames
        burning = [b.position[:2] for b in flames.values() if in_area(split, *b.position[:2], margin_m=150.0)]
        if burning:
            focus = burning[rng.integers(len(burning))]
            return SceneSpec(split, wind, age_s, focus, fires.scene(age_s, focus, FLAME_RANGE_M, SMOKE_RANGE_M))
    raise RuntimeError(f"Found no fire for scene {number}")


def pick_view(rng, spec: SceneSpec, terrain: Terrain):
    """Camera and target: mostly at the flames, sometimes at burnt or untouched ground."""
    kind = rng.choice(["flames", "burnt", "around"], p=[0.6, 0.2, 0.2])
    blocks = {"flames": [b.position for b in spec.scene.flames.values()], "burnt": [b.position for b in spec.scene.scorched.values()]}.get(kind, [])
    near = [p for p in blocks if math.dist(p[:2], spec.focus_xy) < 200.0]
    x, y = near[rng.integers(len(near))][:2] if near else np.add(spec.focus_xy, rng.uniform(-spec.spread_m, spec.spread_m, 2))
    height = math.exp(rng.uniform(*np.log(HEIGHTS_M)))
    down = math.radians(rng.uniform(*LOOK_DOWN_DEG))
    aside, heading = min(height / math.tan(down), MAX_ASIDE_M), rng.uniform(0, 2 * math.pi)
    eye_x, eye_y = x - aside * math.cos(heading), y - aside * math.sin(heading)
    return (np.array([eye_x, eye_y, terrain.height(eye_x, eye_y) + height]), np.array([x, y, terrain.height(x, y)]))


def pick_sun(rng) -> Tuple[float, float]:
    """Height above the horizon and compass direction of the sun, at some daytime hour between spring and autumn."""
    latitude = math.radians(ORIGIN_LAT)
    while True:
        declination, hour = math.radians(rng.uniform(0.0, 23.4)), math.radians(rng.uniform(-90.0, 90.0))
        up = math.sin(latitude) * math.sin(declination) + math.cos(latitude) * math.cos(declination) * math.cos(hour)
        if up > math.sin(math.radians(MIN_SUN_DEG)):
            east = -math.cos(declination) * math.sin(hour)
            north = math.cos(latitude) * math.sin(declination) - math.sin(latitude) * math.cos(declination) * math.cos(hour)
            return math.degrees(math.asin(up)), math.degrees(math.atan2(east, north)) % 360.0


def shows_own_area(split: str, points: np.ndarray, depth_m: np.ndarray) -> bool:
    near = points[depth_m < OWN_AREA_RANGE_M]
    # Half of the gap between two areas belongs to each.
    return bool(in_area(split, near[:, 0], near[:, 1], margin_m=-150.0).all())


def flames_seen(labels: Labels, picture: np.ndarray) -> float:
    """Share of the labelled flames that really are in the picture, or 1 if there are too few to tell."""
    if labels.flames.sum() < MIN_FLAME_PIXELS:
        return 1.0
    return float(looks_like_flame(picture)[labels.flames].mean())


def label_images(labels: Labels, on_map: np.ndarray) -> dict:
    """Layers as they are saved, with IGNORE where the answer can't be seen or isn't known."""
    images = {name: layer.astype(np.uint8) for name, layer in labels.layers().items()}
    for name in ("burnt", "dry", "fuel"):
        images[name][labels.flames | labels.smoke | ~on_map] = IGNORE
    return images


class Recorder:
    def __init__(self, sim: UnrealSim, terrain: Terrain, output_dir: str, seed: int):
        self.sim, self.terrain, self.output_dir, self.seed = sim, terrain, output_dir, seed
        self.labeller = Labeller(terrain)
        self.index_path = os.path.join(output_dir, "index.csv")

    def prepare(self) -> set:
        """Make the folder, or read which pictures an earlier run already saved in it."""
        os.makedirs(self.output_dir, exist_ok=True)
        about_path = os.path.join(self.output_dir, "about.json")
        about = {"seed": self.seed, "ignore": IGNORE, "fuel": list(FUELS), "areas_west_east_south_north_m": {k: list(v) for k, v in AREAS.items()}}
        if os.path.exists(about_path):
            with open(about_path, encoding="utf-8") as f:
                if json.load(f) != about:
                    raise SystemExit(f"{self.output_dir} holds pictures made with other settings. Choose another folder with --output.")
        else:
            with open(about_path, "w", encoding="utf-8") as f:
                json.dump(about, f, indent=2)
        if not os.path.exists(self.index_path):
            return set()
        with open(self.index_path, newline="", encoding="utf-8") as f:
            return {int(row["picture"]) for row in csv.DictReader(f)}

    def warm_up(self) -> None:
        """Look at every kind of flame and at smoke, because Unreal leaves them out until it has prepared them."""
        flames = {(0, i): FlameBlock(0, (15.0 * i, 0.0, self.terrain.height(15.0 * i, 0.0)), 0.0, height, line_m)
                  for i, (height, line_m) in enumerate([(m.height_m, FLAME_LINE_M if m.in_line else None) for m in FLAME_MODELS])}
        middle = np.array([7.5 * len(flames), 0.0, self.terrain.height(7.5 * len(flames), 0.0)])
        self.sim.clear_fires()
        self.sim.show(BurningScene(flames, {(0, 0): tuple(middle)}, {(0, 0): ScorchBlock(tuple(middle))}), time_limit_s=60.0)
        for _ in range(10):
            self.sim.capture(middle + [0.0, -90.0, 60.0], middle)
            time.sleep(1.0)

    def record(self, pictures: int) -> None:
        done = self.prepare()
        try:
            self.warm_up()
            started, made = time.monotonic(), 0
            for scene_number in range(math.ceil(pictures / PICTURES_PER_SCENE)):
                first = scene_number * PICTURES_PER_SCENE
                todo = [n for n in range(first, min(first + PICTURES_PER_SCENE, pictures)) if n not in done]
                if not todo:
                    continue
                spec = make_scene(scene_number, self.terrain, self.seed)
                self.sim.clear_fires()
                self.sim.set_wind(spec.wind)
                self.sim.show(spec.scene, time_limit_s=600.0)
                # Smoke puffs that Unreal has only just met take a moment to appear.
                time.sleep(2.0)
                for number in todo:
                    self.take(number, scene_number, spec)
                    made += 1
                pace = (time.monotonic() - started) / made
                left = pictures - len(done) - made
                print(f"{len(done) + made} of {pictures} pictures, {pace:.1f} s each, about {left * pace / 60:.0f} min left", flush=True)
        finally:
            self.sim.clear_fires()
            self.sim.reset_light()

    def take(self, number: int, scene_number: int, spec: SceneSpec) -> None:
        rng = np.random.default_rng([self.seed, scene_number, number])
        (sun_up, sun_from), visibility = pick_sun(rng), math.exp(rng.uniform(*np.log(VISIBILITIES_M)))
        for _ in range(MAX_TRIES):
            eye, target = pick_view(rng, spec, self.terrain)
            if not in_area(spec.split, *eye[:2]):
                continue
            self.sim.set_light(sun_up, sun_from, visibility, self.terrain.height(*target[:2]))
            # The light from the sky follows the sun with a short delay.
            time.sleep(0.5)
            frame = self.sim.capture(eye, target)
            points, found = Labeller.points(frame, self.sim.camera.focal_px)
            if shows_own_area(spec.split, points, frame.left_depth_m[found]):
                break
        else:
            raise RuntimeError(f"Found no view for picture {number}")
        on_map = np.ones(found.shape, bool)
        on_map[found] = (np.abs(points[:, :2]) <= self.terrain.half_size_m).all(axis=1)
        labels = self.sim.label(self.labeller, frame)
        for _ in range(10):
            seen = flames_seen(labels, frame.left_bgr)
            if seen >= MIN_FLAMES_SEEN:
                break
            time.sleep(1.0)
            frame = self.sim.capture(eye, target)
            labels = self.sim.label(self.labeller, frame)
        else:
            print(f"Left out picture {number}: only {seen:.0%} of its flames can be seen")
            return
        images = label_images(labels, on_map)

        name = os.path.join(spec.split, f"{number:06d}")
        self._write(os.path.join("pictures", name + ".jpg"), frame.left_bgr, [cv2.IMWRITE_JPEG_QUALITY, 95])
        for layer, image in images.items():
            self._write(os.path.join("labels", layer, name + ".png"), image, [])
        row = {
            "picture": number, "split": spec.split, "scene": scene_number,
            "eye_east_m": eye[0], "eye_north_m": eye[1], "eye_up_m": eye[2],
            "target_east_m": target[0], "target_north_m": target[1], "target_up_m": target[2],
            "height_above_ground_m": eye[2] - self.terrain.height(*eye[:2]),
            "fire_age_min": spec.age_s / 60, "wind_ms": spec.wind.speed_10m_ms, "wind_from_deg": spec.wind.from_deg,
            "sun_height_deg": sun_up, "sun_from_deg": sun_from, "visibility_m": visibility,
            "flames_seen": seen,
            **{f"{layer}_share": getattr(labels, layer).mean() for layer in ("flames", "smoke", "burnt", "dry")},
        }
        row = {key: round(float(value), 4) if isinstance(value, (float, np.floating)) else value for key, value in row.items()}
        new = not os.path.exists(self.index_path)
        # Written last, so that a listed picture is always complete.
        with open(self.index_path, "a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, row)
            if new:
                writer.writeheader()
            writer.writerow(row)

    def _write(self, name: str, image: np.ndarray, options) -> None:
        path = os.path.join(self.output_dir, name)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        if not cv2.imwrite(path, image, options):
            raise OSError(f"Could not write {path}")


# Blue, green, red
_FUEL_BGR = np.array([(60, 60, 60), (90, 220, 230), (80, 160, 70), (35, 80, 35), (45, 75, 125), (160, 175, 200)], np.uint8)


def draw_preview(output_dir: str, count: int = 12) -> Optional[str]:
    """The first pictures with their labels below: fuel; dry orange, burnt blue; flames pink, smoke white. Left-out pixels are black."""
    columns = []
    with open(os.path.join(output_dir, "index.csv"), newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for row in rows[:: max(1, len(rows) // count)][:count]:
        name = f"{row['split']}/{int(row['picture']):06d}"
        picture = cv2.imread(os.path.join(output_dir, "pictures", name + ".jpg"))
        flames, smoke, burnt, dry, fuel = (
            cv2.imread(os.path.join(output_dir, "labels", layer, name + ".png"), cv2.IMREAD_GRAYSCALE)
            for layer in ("flames", "smoke", "burnt", "dry", "fuel"))
        kinds, ground, fire = _FUEL_BGR[np.where(fuel == IGNORE, 0, fuel)], picture // 2, picture // 2
        kinds[fuel == IGNORE] = 0
        ground[dry == 1], ground[burnt == 1], ground[burnt == IGNORE] = (0, 140, 255), (200, 60, 0), 0
        fire[smoke == 1], fire[flames == 1] = 255, (255, 0, 255)
        columns.append(cv2.resize(np.vstack([picture, kinds, ground, fire]), None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA))
    if not columns:
        return None
    path = os.path.join(output_dir, "preview.jpg")
    cv2.imwrite(path, np.hstack(columns))
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--pictures", type=int, default=2000, help="how many the set should have in the end")
    parser.add_argument("--output", default=os.path.join(get_project_paths().captured_images_dir, "training_set"))
    parser.add_argument("--seed", type=int, default=0, help="another number gives other pictures")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=41451)
    args = parser.parse_args()
    terrain = load_izmir()
    sim = UnrealSim(StereoCameraConfig(max_depth_m=LABEL_RANGE_M), host=args.host, port=args.port)
    try:
        sim.connect()
        Recorder(sim, terrain, args.output, args.seed).record(args.pictures)
    except SimulatorError as exc:
        sys.exit(f"FAIL  {exc}")
    print(f"Done: {args.output}\nLook at {draw_preview(args.output)} first.")


if __name__ == "__main__":
    main()
