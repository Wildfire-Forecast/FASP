"""Score the app's spread forecasts against fires whose true outline is known.

    python -m lustra.accuracy.sim_forecast_test run OUT_DIR
    python -m lustra.accuracy.sim_forecast_test score OUT_DIR

``run`` flies the whole app in the simulator: it detects, maps and forecasts one
spreading fire per run from camera images alone. Only the camera position uses
the true fire, standing in for a pilot who keeps the head of the fire in view.
The simulated spread shares no code or formulas with the forecast.

``score`` compares each forecast with the true outline at the moment it was made
for, next to two baselines that start from the same mapped outline: a fire that
stops growing, and the forecast without the observed-speed correction.
"""

from __future__ import annotations

import argparse
import bisect
import csv
import json
import math
import os
import statistics
import time
from collections import defaultdict

import cv2
import numpy as np
from shapely.geometry import Polygon, box
from shapely.ops import unary_union

from ..app import LustraApp
from ..config import get_project_paths
from ..prediction import PredictionEngine
from ..prediction.weather import WeatherSnapshot
from ..vision.fire_tracker import FireTracker
from ..world.fires import SpreadingFires, Wind
from ..world.layout import GRID_RANGE, TILE_SIZE_M
from .ground_truth import FireSpawnSpec

WIND_FROM_DEG = 270.0
HORIZONS_MIN = (0.5, 1.0, 2.0)
# (wind speed in m/s, seed, starting y). The fires start upwind, with 150 m to run.
RUNS = [(wind, seed, y) for wind in (2.0, 4.0) for seed, y in ((0, -30.0), (1, 0.0), (2, 30.0))]
START_X = -60.0
# The simulated fires stop here.
WORLD = box(*[-(GRID_RANGE + 0.5) * TILE_SIZE_M] * 2, *[(GRID_RANGE - 0.5) * TILE_SIZE_M] * 2)
ORIGIN = (38.37, 27.205)


class PilotedApp(LustraApp):
    """The app, with a pilot who follows the head of the fire and lands after ``duration_s``."""

    def __init__(self, out_dir, spec, seed, wind_ms, duration_s, height_m, offset_m, detector, **kwargs):
        super().__init__(seed=seed, wind_speed_ms=wind_ms, wind_from_deg=WIND_FROM_DEG,
                         forecast_minutes=HORIZONS_MIN, origin_lat=ORIGIN[0], origin_lon=ORIGIN[1], **kwargs)
        self.fires = SpreadingFires([spec], Wind(wind_ms, WIND_FROM_DEG), seed)
        self.duration_s, self.height_m, self.offset_m = duration_s, height_m, offset_m
        self.detector, self._detector_started, self._detector_ready = detector, True, True
        self.out_dir = out_dir
        for name in ("true_outlines_jsonl", "forecasts_jsonl", "detection_accuracy_csv", "tracking_accuracy_csv"):
            setattr(self, name, os.path.join(out_dir, os.path.basename(getattr(self, name))))
        self._init_detection_accuracy_csv()
        self._init_tracking_accuracy_csv()
        self._last_photo_s = 0.0

    def handle_movement(self, key):
        elapsed_s = time.time() - self._fires_lit_at
        points = [p for ring in self.fires.truth(elapsed_s)[0].outlines for p in ring]
        xs, ys = zip(*points)
        head = max(xs)  # the wind blows toward +x
        target = np.array([head - min((head - min(xs)) / 2.0, 25.0), (min(ys) + max(ys)) / 2.0, 0.0], np.float32)
        self.cam_target = target
        self.base_eye_pos = target + np.array([0.0, -self.offset_m, self.height_m], np.float32)
        self.drone_height_m = self.height_m

    def handle_save(self, key, debug_left, *_):
        now = time.time()
        if now - self._last_photo_s >= 20.0:
            self._last_photo_s = now
            cv2.imwrite(os.path.join(self.out_dir, f"view_{now - self._fires_lit_at:03.0f}s.jpg"), debug_left)

    def fly(self):
        wait_key = cv2.waitKey

        def quit_when_done(delay):
            wait_key(delay)
            return ord("q") if time.time() - self._fires_lit_at > self.duration_s else 255

        cv2.waitKey = quit_when_done
        try:
            self.run()
        finally:
            cv2.waitKey = wait_key
        if self._prediction_thread is not None:
            self._prediction_thread.join()


def run(out_dir, runs, seconds, height_m, offset_m, detector=None, **kwargs):
    if detector is None:
        from ..vision.detection import YoloDetector
        detector = YoloDetector(get_project_paths().model_path, default_confidence=0.40)
        # The first detection is slow.
        detector.detect(np.zeros((640, 576, 3), np.uint8), 576, 640, conf_thres=0.4)
    for wind_ms, seed, y in runs:
        folder = os.path.join(out_dir, f"wind{wind_ms:g}_seed{seed}")
        os.makedirs(folder)
        spec = FireSpawnSpec("fire", (START_X, y), radius_m=4.0, flame_count=0, max_scale=5.0)
        with open(os.path.join(folder, "run.json"), "w", encoding="utf-8") as f:
            json.dump({"wind_ms": wind_ms, "seed": seed, "start_xy": spec.center_xy,
                       "height_m": height_m, "offset_m": offset_m}, f)
        PilotedApp(folder, spec, seed, wind_ms, seconds, height_m, offset_m, detector, **kwargs).fly()


def read_jsonl(path):
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def area(rings):
    """Union of the rings, inside the world."""
    return unary_union([Polygon(r).buffer(0) for r in rings if len(r) >= 3]).intersection(WORLD)


def overlap(a, b):
    """Intersection over union; None when both are empty."""
    union = a.union(b).area
    return a.intersection(b).area / union if union > 0 else None


def uncorrected(engine, tracker, rings):
    """The forecast from the same outline, at Rothermel's own speed: horizon in minutes -> rings."""
    features = [{"type": "Feature", "properties": {"track_id": i},
                 "geometry": {"type": "Polygon", "coordinates": [[tracker.world_xy_to_lonlat(p) for p in r + r[:1]]]}}
                for i, r in enumerate(rings)]
    to_xy = tracker.lonlat_converter()
    found = defaultdict(list)
    for f in engine.predict({"type": "FeatureCollection", "features": features}, horizons_min=HORIZONS_MIN)["features"]:
        found[f["properties"]["horizon_min"]].append([to_xy(p) for p in f["geometry"]["coordinates"][0][:-1]])
    return found


def score_run(folder):
    """One row per forecast and horizon that ended before the run did."""
    with open(os.path.join(folder, "run.json"), encoding="utf-8") as f:
        info = json.load(f)
    truths = read_jsonl(os.path.join(folder, "true_fire_outlines.jsonl"))
    times = [t["timestamp_unix"] for t in truths]

    def truth_at(moment):
        i = bisect.bisect_left(times, moment)
        if i == len(times):
            return None
        if i > 0 and moment - times[i - 1] < times[i] - moment:
            i -= 1
        return area(truths[i]["outlines_xy"])

    tracker = FireTracker(origin_lat=ORIGIN[0], origin_lon=ORIGIN[1])
    engine = PredictionEngine(weather_override=WeatherSnapshot(
        latitude=ORIGIN[0], longitude=ORIGIN[1], timestamp_iso="", temperature_c=30.0, relative_humidity_pct=25.0,
        wind_speed_10m_ms=info["wind_ms"], wind_direction_10m_deg=WIND_FROM_DEG))
    rows = []
    for record in read_jsonl(os.path.join(folder, "fire_forecasts.jsonl")):
        made = record["timestamp_unix"]
        mapped_rings = [m["outline_xy"] for m in record["mapped_outlines"]]
        mapped, start = area(mapped_rings), truth_at(made)
        plain = uncorrected(engine, tracker, mapped_rings)
        for horizon in HORIZONS_MIN:
            forecasts = [f for f in record["forecasts"] if abs(f["horizon_min"] - horizon) < 1e-6]
            later = truth_at(made + horizon * 60.0)
            if not forecasts or start is None or later is None:
                continue
            forecast, no_speed = area(f["outline_xy"] for f in forecasts), area(plain[horizon])
            new = later.difference(start)
            rows.append({
                "run": os.path.basename(folder), "wind_ms": info["wind_ms"], "horizon_min": horizon,
                "made_after_s": made - truths[0]["fires_lit_at_unix"],
                "speed_factor": max(f["speed_factor"] for f in forecasts),
                "corrected": any(f["speed_factor"] != 1.0 for f in forecasts),
                "map_overlap": overlap(mapped, start),
                "forecast_overlap": overlap(forecast, later),
                "no_correction_overlap": overlap(no_speed, later),
                "no_growth_overlap": overlap(mapped, later),
                # Only ground that burnt after the forecast was made, leaving out what burnt before.
                "forecast_new_ground": overlap(forecast.difference(start), new),
                "no_correction_new_ground": overlap(no_speed.difference(start), new),
                "true_area_m2": later.area, "forecast_area_m2": forecast.area, "mapped_area_m2": mapped.area,
                "start_area_m2": start.area,
                "head_error_m": forecast.bounds[2] - later.bounds[2],
                "map_head_error_m": mapped.bounds[2] - start.bounds[2] if not mapped.is_empty else math.nan,
                "true_head_advance_m": later.bounds[2] - start.bounds[2],
                "reaches_edge": later.bounds[2] >= WORLD.bounds[2] - 1.0,
            })
    return rows


def median_of_runs(rows, key):
    """Median over runs of each run's median, so long runs don't count for more."""
    by_run = defaultdict(list)
    for r in rows:
        if r[key] is not None and not math.isnan(r[key]):
            by_run[r["run"]].append(r[key])
    return statistics.median(statistics.median(v) for v in by_run.values()) if by_run else math.nan


def score(out_dir):
    folders = sorted(e.path for e in os.scandir(out_dir) if e.is_dir())
    rows = [row for folder in folders for row in score_run(folder)]
    if not rows:
        raise SystemExit("No forecast could be scored.")
    with open(os.path.join(out_dir, "forecast_scores.csv"), "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, rows[0])
        writer.writeheader()
        writer.writerows(rows)
    columns = [("map", "map_overlap"), ("forecast", "forecast_overlap"), ("no corr", "no_correction_overlap"),
               ("no growth", "no_growth_overlap"), ("new", "forecast_new_ground"), ("new nocor", "no_correction_new_ground"),
               ("head err", "head_error_m"), ("advance", "true_head_advance_m"), ("factor", "speed_factor")]
    print("Median over runs of each run's median. Overlaps are intersection over union; lengths in metres.")
    print(f"{'group':<16}{'min':>5}{'n':>5}{'corr':>5}" + "".join(f"{title:>10}" for title, _ in columns))
    groups = [("all", rows)]
    groups += [(f"wind {w:g} m/s", [r for r in rows if r["wind_ms"] == w]) for w in sorted({r["wind_ms"] for r in rows})]
    groups += [(name, [r for r in rows if r["run"] == name]) for name in sorted({r["run"] for r in rows})]
    for name, group in groups:
        for horizon in HORIZONS_MIN:
            part = [r for r in group if r["horizon_min"] == horizon]
            if part:
                values = "".join(f"{median_of_runs(part, key):>10.2f}" for _, key in columns)
                print(f"{name:<16}{horizon:>5g}{len(part):>5}{sum(r['corrected'] for r in part):>5}{values}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("run", "score"))
    parser.add_argument("out_dir")
    parser.add_argument("--seconds", type=float, default=240.0, help="Length of each run.")
    parser.add_argument("--height-m", type=float, default=60.0)
    parser.add_argument("--offset-m", type=float, default=20.0, help="How far beside the fire the drone hovers.")
    parser.add_argument("--first-runs", type=int, default=len(RUNS), help="Only do the first N runs.")
    args = parser.parse_args()
    if args.command == "run":
        run(args.out_dir, RUNS[:args.first_runs], args.seconds, args.height_m, args.offset_m)
    score(args.out_dir)


if __name__ == "__main__":
    main()
