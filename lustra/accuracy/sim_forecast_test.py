"""Score the app's spread forecasts against fires whose true outline is known.

    python -m lustra.accuracy.sim_forecast_test run OUT_DIR [--first-runs 1]
    python -m lustra.accuracy.sim_forecast_test score OUT_DIR

``run`` flies the whole app in the simulator: it detects, maps and forecasts one
spreading fire per run from camera images alone. Only the camera position uses
the true fire, standing in for a pilot who keeps the head of the fire in view.
The simulated spread shares no code or formulas with the forecast.
With ``--detector labels`` the simulator's own fire labels replace YOLO, which
separates errors of the forecast from errors of the detector.

``score`` compares each forecast with the true outline at the moment it was made
for, next to two baselines that start from the same mapped outline: a fire that
stops growing, and the forecast without the observed-speed correction. The true
fire is worked out again from its seed, so a flight of a few minutes is enough to
score forecasts an hour ahead. Score with the same map and fire code as flown.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import statistics
import time
from collections import Counter, defaultdict
from functools import lru_cache

import cv2
import numpy as np
from shapely.geometry import Polygon, box
from shapely.ops import unary_union

from ..app import LustraApp
from ..config import get_project_paths
from ..prediction import PredictionEngine, SpreadObserver
from ..prediction.weather import WeatherSnapshot
from ..vision.fire_tracker import FireTracker
from ..world.fires import MAX_SPREAD_S, Fires, Wind
from ..world.terrain import ORIGIN_LAT, ORIGIN_LON, ForecastTerrain, load_izmir
from .ground_truth import FireSpawnSpec

WIND_FROM_DEG = 270.0
HORIZONS_MIN = (1.0, 2.0, 15.0, 30.0, 60.0)
# (wind speed in m/s, seed, starting y). The fires start upwind, with 3 km of map ahead of them.
RUNS = [(wind, seed, y) for seed, y in ((0, -600.0), (1, 0.0), (2, 600.0)) for wind in (4.0, 2.0)]
START_X = -1300.0
DRONE_SPEED_MS = 10.0
PHOTO_EVERY_S = 30.0


def spread_fire(info):
    spec = FireSpawnSpec("fire", tuple(info["start_xy"]), radius_m=6.0)
    return Fires.spreading([spec], load_izmir(), Wind(info["wind_ms"], WIND_FROM_DEG), info["seed"])


class LabelDetector:
    """Stands in for YOLO: one box around each patch of the simulator's fire labels."""

    def __init__(self):
        self.app = None

    def detect(self, image, width, height, conf_thres):
        labels = (self.app.current_left_fire_ids >= 0).astype(np.uint8)
        # Join flames of one front that trees separate.
        count, _, boxes, _ = cv2.connectedComponentsWithStats(cv2.dilate(labels, np.ones((25, 25), np.uint8)))
        found = []
        for i in range(1, count):
            x, y, w, h, _ = boxes[i]
            rows, cols = np.nonzero(labels[y:y + h, x:x + w])
            if rows.size < 25:
                continue
            x1, x2, y1, y2 = (int(v) for v in (x + cols.min(), x + cols.max(), y + rows.min(), y + rows.max()))
            found.append({"x1": x1, "y1": y1, "x2": x2, "y2": y2, "cx": (x1 + x2) // 2, "cy": (y1 + y2) // 2,
                          "conf": 1.0, "class_name": "fire"})
        return found


class RecordingObserver(SpreadObserver):
    """Saves what the speed measurement gets to see, so that it can be repeated without the simulator."""

    def __init__(self, path):
        super().__init__()
        self._path = path

    def add(self, fire_geojson, footprint_lonlat, time_s):
        before = self._snapshots[-1] if self._snapshots else None
        super().add(fire_geojson, footprint_lonlat, time_s)
        if self._snapshots[-1] is not before:
            with open(self._path, "a", encoding="utf-8") as f:
                f.write(json.dumps({"timestamp_unix": time_s, "fires": fire_geojson, "view": footprint_lonlat}) + "\n")


class PilotedApp(LustraApp):
    """The app, with a pilot who follows the head of the fire and lands after ``duration_s``."""

    def __init__(self, out_dir, info, duration_s, detector, **kwargs):
        spec = FireSpawnSpec("fire", tuple(info["start_xy"]), radius_m=6.0)
        super().__init__(seed=info["seed"], wind_speed_ms=info["wind_ms"], wind_from_deg=WIND_FROM_DEG,
                         forecast_minutes=HORIZONS_MIN, fire_specs=[spec], **kwargs)
        self.duration_s, self.height_m, self.offset_m = duration_s, info["height_m"], info["offset_m"]
        self.detector, self._detector_started, self._detector_ready = detector, True, True
        if isinstance(detector, LabelDetector):
            detector.app = self
        self.out_dir = out_dir
        for name in ("true_outlines_jsonl", "forecasts_jsonl", "detection_accuracy_csv", "tracking_accuracy_csv"):
            setattr(self, name, os.path.join(out_dir, os.path.basename(getattr(self, name))))
        self._init_detection_accuracy_csv()
        self._init_tracking_accuracy_csv()
        self.spread_observer = RecordingObserver(os.path.join(out_dir, "observations.jsonl"))
        self._last_photo_s = self._last_plan_s = 0.0
        self._last_move_s = None
        self._goal_xy = self._target_xy = np.array(spec.center_xy)
        self._place_camera()

    def _place_camera(self):
        x, y = self._target_xy
        self.cam_target = np.array([x, y, self.terrain.height(x, y)], np.float32)
        y -= self.offset_m
        self.base_eye_pos = np.array([x, y, self.terrain.height(x, y) + self.height_m], np.float32)
        self.drone_height_m = self.height_m

    def handle_movement(self, key):
        now = time.time()
        if now - self._last_plan_s >= 1.0:
            self._last_plan_s = now
            points = np.array([p for ring in self.fires.truth(now - self._fires_lit_at)[0].outlines for p in ring])
            head = points[:, 0].max()  # the wind blows toward +x
            front = points[points[:, 0] > head - 20.0]
            self._goal_xy = np.array([head - min((head - points[:, 0].min()) / 2.0, 25.0), front[:, 1].mean()])
        step = self._goal_xy - self._target_xy
        reach = DRONE_SPEED_MS * (now - (self._last_move_s or now))
        self._last_move_s = now
        self._target_xy = self._target_xy + step * min(1.0, reach / max(float(np.hypot(*step)), 1e-6))
        self._place_camera()

    def handle_save(self, key, debug_left, *_):
        now = time.time()
        if now - self._last_photo_s >= PHOTO_EVERY_S:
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


def run(out_dir, runs, seconds, height_m, offset_m, detector, **kwargs):
    for wind_ms, seed, y in runs:
        folder = os.path.join(out_dir, f"wind{wind_ms:g}_seed{seed}")
        os.makedirs(folder)
        info = {"wind_ms": wind_ms, "seed": seed, "start_xy": (START_X, y), "height_m": height_m,
                "offset_m": offset_m, "detector": type(detector).__name__}
        with open(os.path.join(folder, "run.json"), "w", encoding="utf-8") as f:
            json.dump(info, f)
        PilotedApp(folder, info, seconds, detector, **kwargs).fly()


def load_yolo():
    from ..vision.detection import YoloDetector
    detector = YoloDetector(get_project_paths().model_path, default_confidence=0.40)
    # The first detection is slow.
    detector.detect(np.zeros((640, 576, 3), np.uint8), 576, 640, conf_thres=0.4)
    return detector


def read_jsonl(path):
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def area(rings):
    """Union of the rings, inside the map."""
    half = load_izmir().half_size_m
    return unary_union([Polygon(r).buffer(0) for r in rings if len(r) >= 3]).intersection(box(-half, -half, half, half))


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
    lit_at = truths[0]["fires_lit_at_unix"]
    fires, half = spread_fire(info), load_izmir().half_size_m
    if abs(fires.truth(truths[-1]["timestamp_unix"] - lit_at)[0].area_m2 - truths[-1]["area_m2"]) > 1.0:
        raise SystemExit(f"{folder} was flown with another map or fire model, so its true fire can't be worked out again.")

    @lru_cache(maxsize=None)
    def truth_at(moment):
        """The true fire, or None once it is too old or has reached the edge of the map."""
        if moment - lit_at > MAX_SPREAD_S:
            return None
        fire = area(fires.truth(moment - lit_at)[0].outlines)
        return fire if max(abs(v) for v in fire.bounds) < half - fires.cell_m else None

    tracker = FireTracker(origin_lat=ORIGIN_LAT, origin_lon=ORIGIN_LON)
    to_xy = tracker.lonlat_converter()
    engine = PredictionEngine(
        weather_override=WeatherSnapshot(
            latitude=ORIGIN_LAT, longitude=ORIGIN_LON, timestamp_iso="", temperature_c=30.0, relative_humidity_pct=25.0,
            wind_speed_10m_ms=info["wind_ms"], wind_direction_10m_deg=WIND_FROM_DEG),
        use_terrain=True, terrain_provider=ForecastTerrain(load_izmir(), lambda lon, lat: to_xy((lon, lat))))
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
                "made_after_s": made - lit_at,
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
                "true_width_m": start.bounds[3] - start.bounds[1],
                "mapped_width_m": mapped.bounds[3] - mapped.bounds[1] if not mapped.is_empty else math.nan,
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
    columns = [("map", "map_overlap"), ("fcast", "forecast_overlap"), ("nocorr", "no_correction_overlap"),
               ("nogrow", "no_growth_overlap"), ("new", "forecast_new_ground"), ("newnoc", "no_correction_new_ground"),
               ("hd err", "head_error_m"), ("advance", "true_head_advance_m"), ("factor", "speed_factor")]
    for folder in folders:
        with open(os.path.join(folder, "detection_accuracy_log.csv"), encoding="utf-8", newline="") as f:
            frames = list(csv.DictReader(f))
        counts = Counter(frame["outcome"] for frame in frames)
        seconds = float(frames[-1]["timestamp_unix"]) - float(frames[0]["timestamp_unix"])
        made = {r["made_after_s"]: r for r in rows if r["run"] == os.path.basename(folder)}.values()
        wide = [r for r in made if r["true_width_m"] >= 40.0]
        print(f"{os.path.basename(folder)}: {len(frames) / seconds:.1f} frames/s, fire seen in {counts['TP']} and missed in "
              f"{counts['FN']} frames, {counts['FP']} false alarms; speed correction on in "
              f"{sum(r['corrected'] for r in made)} of {len(made)} forecasts, "
              f"{sum(r['corrected'] for r in wide)} of {len(wide)} once the fire was 40 m wide")
    print("Median over runs of each run's median. Overlaps are intersection over union; lengths in metres.")
    print(f"{'group':<12}{'min':>4}{'n':>4}{'corr':>5}" + "".join(f"{title:>8}" for title, _ in columns))
    groups = [("all", rows)]
    groups += [(f"wind {w:g} m/s", [r for r in rows if r["wind_ms"] == w]) for w in sorted({r["wind_ms"] for r in rows})]
    groups += [(name, [r for r in rows if r["run"] == name]) for name in sorted({r["run"] for r in rows})]
    for name, group in groups:
        for horizon in HORIZONS_MIN:
            part = [r for r in group if r["horizon_min"] == horizon]
            if part:
                values = "".join(f"{median_of_runs(part, key):>8.2f}" for _, key in columns)
                print(f"{name:<12}{horizon:>4g}{len(part):>4}{sum(r['corrected'] for r in part):>5}{values}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("run", "score"))
    parser.add_argument("out_dir")
    parser.add_argument("--seconds", type=float, default=480.0, help="Length of each run.")
    parser.add_argument("--height-m", type=float, default=90.0, help="Above the ground.")
    parser.add_argument("--offset-m", type=float, default=35.0, help="How far beside the fire the drone hovers.")
    parser.add_argument("--detector", choices=("yolo", "labels"), default="yolo")
    parser.add_argument("--first-runs", type=int, default=len(RUNS), help="Only do the first N runs.")
    args = parser.parse_args()
    if args.command == "run":
        run(args.out_dir, RUNS[:args.first_runs], args.seconds, args.height_m, args.offset_m,
            load_yolo() if args.detector == "yolo" else LabelDetector())
    score(args.out_dir)


if __name__ == "__main__":
    main()
