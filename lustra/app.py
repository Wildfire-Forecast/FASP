import json
import math
import os
import threading
import time
import csv
from collections import deque

import cv2
import numpy as np
from shapely.geometry import Polygon
from shapely.ops import unary_union

from .accuracy.forecast_log import append_forecast
from .accuracy.ground_truth import FIRE_SPAWN_SPECS
from .config import get_project_paths
from .dashboard import Dashboard
from .prediction import PredictionEngine, SpreadObserver
from .prediction.weather import WeatherSnapshot
from .sim import StereoCameraConfig, UnrealSim
from .visualization import draw_topdown_map
from .vision.camera import get_parallel_stereo_views
from .vision.fire_tracker import FireTracker
from .vision.geometry import camera_ray_to_world, get_camera_basis, pixel_to_camera_ray
from .vision.stereo import StereoProcessor
from .world.fires import Fires, Wind
from .world.terrain import ORIGIN_LAT, ORIGIN_LON, ForecastTerrain, load_izmir

os.environ["KMP_WARNINGS"] = "0"

NO_KEY = 255  # what cv2.waitKey gives, in its last byte


def _merged(rings):
    """Total area of some outlines and the outlines of their union, so shared ground counts once."""
    union = unary_union([Polygon(r).buffer(0) for r in rings if len(r) >= 3])
    parts = [p for p in getattr(union, "geoms", [union]) if p.geom_type == "Polygon" and not p.is_empty]
    return union.area, [[[round(x, 1), round(y, 1)] for x, y in p.exterior.coords[:-1]] for p in parts]


def _number(value):
    """JSON has no NaN."""
    return None if value is None or not np.isfinite(value) else float(value)


class LustraApp:
    def __init__(self, verbose=False, drone_height_m=45.0, origin_lat=ORIGIN_LAT, origin_lon=ORIGIN_LON,
                 sim_host="127.0.0.1", seed=0, spreading=True, wind_speed_ms=4.0, wind_from_deg=270.0,
                 forecast_minutes=(15.0, 30.0, 60.0), fire_specs=FIRE_SPAWN_SPECS):
        print("[startup] Initializing Lustra app...", flush=True)
        self.verbose = bool(verbose)
        self.drone_height_m = float(drone_height_m)
        self._init_origin_lat = float(origin_lat)
        self._init_origin_lon = float(origin_lon)
        self.left_window_name = "Left Eye (Reference)"
        self.paths = get_project_paths()
        os.makedirs(self.paths.captured_images_dir, exist_ok=True)

        self.clicked_point = None
        self.pending_click_point = None
        self.clicked_ground_point = None
        self.clicked_depth_value = None
        self.clicked_range_value = None
        self.clicked_error_band_value = np.nan
        self.saved_ground_points = []


        self.camera = StereoCameraConfig()
        self.render_width, self.render_height = self.camera.width, self.camera.height
        wind = Wind(float(wind_speed_ms), float(wind_from_deg))
        self.sim = UnrealSim(self.camera, wind, host=sim_host)
        self.terrain = load_izmir()
        make_fires = Fires.spreading if spreading else Fires.static
        self.fires = make_fires(fire_specs, self.terrain, wind, seed)
        self._fires_lit_at = None
        self._last_flame_update = 0.0

        self.cam_up = np.array([0.0, 0.0, 1.0], dtype=np.float32)
        # West of the fires, looking down at the first one.
        self.cam_target = np.array([15.0, 15.0, self.terrain.height(15.0, 15.0)], dtype=np.float32)
        self.base_eye_pos = np.array(
            [-45.0, 5.0, self.terrain.height(-45.0, 5.0) + self.drone_height_m], dtype=np.float32)
        self.baseline_m = self.camera.baseline_m

        fov_rad = np.deg2rad(self.camera.fov_deg)
        self.fy = (self.render_height / 2.0) / np.tan(fov_rad / 2.0)
        self.fx = self.fy * (self.render_width / self.render_height)

        self.detector = None
        self._detector_thread = None
        self._detector_started = False
        self._detector_ready = False
        self._detector_error = None
        self._detector_wait_printed = False

        self.stereo_processor = StereoProcessor(self.fx, self.baseline_m)
        self.num_disp = self.stereo_processor.num_disp

        self.width = self.render_width - self.num_disp
        self.height = self.render_height
        self.cx = self.render_width / 2.0 - self.num_disp
        self.cy = self.render_height / 2.0

        self.conf_threshold = 0.40

        self.move_speed = 4
        self.img_counter = self._next_image_counter()
        self.frame_i = 0
        self.show_stereo = True
        self.clicked_abs_errors_m = deque(maxlen=5000)
        self.clicked_rel_errors_pct = deque(maxlen=5000)
        self.depth_compare_csv = os.path.join(self.paths.captured_images_dir, "clicked_depth_comparisons.csv")
        self.last_clicked_comparison = None
        self.fire_ground_truth = []
        self.detection_accuracy_csv = os.path.join(self.paths.captured_images_dir, "detection_accuracy_log.csv")
        self.detection_visibility_px_threshold = 25
        self.tracking_accuracy_csv = os.path.join(self.paths.captured_images_dir, "tracking_accuracy_log.csv")
        self.true_outlines_jsonl = os.path.join(self.paths.captured_images_dir, "true_fire_outlines.jsonl")
        self.forecasts_jsonl = os.path.join(self.paths.captured_images_dir, "fire_forecasts.jsonl")
        self.current_left_eye = self.base_eye_pos.copy()
        self.current_left_target = self.cam_target.copy()
        self.current_left_depth_m = None
        self.current_left_fire_ids = None
        self.dashboard = None
        self._frames_per_s = None
        self._pictures_saved = 0
        self._true_outlines = []
        # Defaults to where the simulated terrain really is (south of Buca/İzmir).
        # Override per launch via --origin-lat / --origin-lon.
        self.map_origin_lat = self._init_origin_lat
        self.map_origin_lon = self._init_origin_lon
        # Tighter merge defaults: a 6 m centroid threshold + a 2-cell merge
        # dilation lets visually separate fires fuse into a single elongated
        # track once their grids drift toward each other. Pull both knobs
        # down so two genuinely separate fires stay as two GeoJSON features.
        #
        # Fire tracker also runs a stricter gain/decay ratio (1.5 / 1.0 →
        # 40 % breakeven detection rate, up from the default 33 %) so
        # bridge cells from occasional wide YOLO bboxes die faster. The
        # dry tracker keeps the default 2 / 1 because dry detection is
        # noisier and would erode legitimate edges at the stricter ratio.
        self.fire_tracker = FireTracker(
            origin_lat=self.map_origin_lat,
            origin_lon=self.map_origin_lon,
            distance_threshold_m=2.5,
            ttl_s=4.0,
            min_hits=2,
            merge_dilate_cells=0,
            merge_overlap_min_cells=6,
            gain_per_s=1.5,
            decay_per_s=1.0,
            # Headroom above activation so edges keep a reserve against
            # YOLO bbox wobble — a cell heavily detected for ~2 s saturates
            # at 3.0 and survives roughly 3 s of unbroken misses before
            # falling below activation. Dry tracker stays at the default
            # 1.0 ceiling for now since it isn't suffering edge erosion.
            max_cell_value=3.0,
        )
        self.dry_tracker = FireTracker(
            origin_lat=self.map_origin_lat,
            origin_lon=self.map_origin_lon,
            distance_threshold_m=2.5,
            ttl_s=4.0,
            min_hits=2,
            merge_dilate_cells=0,
            merge_overlap_min_cells=6,
        )
        self._fire_map_interval_s = 1.0
        self._last_fire_map_write = 0.0
        self._origin_command_path = os.path.join(self.paths.root_dir, "origin_command.json")
        self._origin_command_seq = -1
        # Clean any stale command from a previous session so a leftover file
        # can't out-rank fresh clicks (the seq lives in the file, not memory).
        try:
            os.remove(self._origin_command_path)
        except FileNotFoundError:
            pass

        # The forecast has to see the wind that drives the simulated fires.
        # Live weather at the map origin has nothing to do with them.
        self.prediction_engine = PredictionEngine.with_maps(
            os.path.join(self.paths.root_dir, "maps"),
            weather_override=WeatherSnapshot(
                latitude=self.map_origin_lat,
                longitude=self.map_origin_lon,
                timestamp_iso="",
                temperature_c=30.0,
                relative_humidity_pct=25.0,
                wind_speed_10m_ms=wind.speed_10m_ms,
                wind_direction_10m_deg=wind.from_deg,
            ) if spreading else None,
            use_terrain=True,
            terrain_provider=ForecastTerrain(
                self.terrain, lambda lon, lat: self.fire_tracker.lonlat_converter()((lon, lat))),
        )
        self.spread_observer = SpreadObserver()
        self.prediction_horizons_min = tuple(float(m) for m in forecast_minutes)
        self._prediction_interval_s = 15.0
        self._last_prediction_at = 0.0
        self._latest_prediction_geojson = {"type": "FeatureCollection", "features": []}
        self._latest_weather_block = None
        self._latest_prediction_at = 0.0
        self._prediction_thread = None
        self._prediction_lock = threading.Lock()

        self._init_depth_compare_csv()
        self._init_detection_accuracy_csv()
        self._init_tracking_accuracy_csv()

    def _next_image_counter(self) -> int:
        import re
        existing = [
            f for f in os.listdir(self.paths.captured_images_dir)
            if re.match(r"rect_left_(\d+)\.png", f)
        ]
        if not existing:
            return 0
        indices = [int(re.match(r"rect_left_(\d+)\.png", f).group(1)) for f in existing]
        return max(indices) + 1

    def _show_clean_window(self, name, image):
        cv2.namedWindow(name, cv2.WINDOW_NORMAL | cv2.WINDOW_GUI_NORMAL)
        cv2.imshow(name, image)

    def _load_detector_worker(self):
        try:
            print("[startup] Importing YOLO runtime...", flush=True)
            from .vision.detection import YoloDetector

            print(f"[startup] Loading YOLO model: {self.paths.model_path}", flush=True)
            self.detector = YoloDetector(self.paths.model_path, default_confidence=0.40)
            self._detector_ready = True
            print("[startup] YOLO ready.", flush=True)
        except Exception as exc:
            self._detector_error = exc
            print(f"[startup] YOLO failed to load: {exc}", flush=True)

    def _start_detector_loading(self):
        if self._detector_started:
            return
        self._detector_started = True
        self._detector_thread = threading.Thread(target=self._load_detector_worker, daemon=True)
        self._detector_thread.start()

    def setup_simulation(self):
        print("[startup] Connecting to Unreal...", flush=True)
        self.sim.connect()
        print("[startup] Lighting fires...", flush=True)
        self.fire_ground_truth = [{"name": name, "fire_id": i}
                                  for i, name in enumerate(self.fires.names)]
        self._fires_lit_at = time.time()
        self.update_fires(self._fires_lit_at)

    def update_fires(self, timestamp_s):
        """Let the simulated fires grow, about once a second, and log their true outlines."""
        if timestamp_s - self._last_flame_update < 1.0:
            return
        self._last_flame_update = timestamp_s
        elapsed_s = timestamp_s - self._fires_lit_at
        # Only what the camera could see: depth ends at max_depth_m, but smoke shows from further away.
        reach_m = self.camera.max_depth_m
        self.sim.show(self.fires.scene(elapsed_s, self.base_eye_pos[:2], reach_m, 3 * reach_m))
        truths = self.fires.truth(elapsed_s)
        self._true_outlines = [ring for truth in truths for ring in truth.outlines]
        with open(self.true_outlines_jsonl, "a", encoding="utf-8") as f:
            for gt, truth in zip(self.fire_ground_truth, truths):
                gt["center_xy"], gt["radius_m"] = truth.center_xy, truth.radius_m
                f.write(json.dumps({
                    "timestamp_unix": timestamp_s,
                    "fires_lit_at_unix": self._fires_lit_at,
                    "name": truth.name,
                    "area_m2": truth.area_m2,
                    "outlines_xy": truth.outlines,
                }) + "\n")

    def print_controls(self):
        print("Intrinsics:", "fx=", self.fx, "fy=", self.fy, "cx=", self.cx, "cy=", self.cy)
        print("Mode:", "VERBOSE (-v)" if self.verbose else "DEFAULT")
        print(f"Drone height above the ground (m): {self.drone_height_m:.2f}")
        print("------ Drone Controls (in the Lustra window) -----")
        print("Press 'w' to move forwards.")
        print("Press 'x' to move backwards.")
        print("Press 'a' to move left.")
        print("Press 'd' to move right.")
        print("Press 'r' to move up.")
        print("Press 'f' to move down.")
        print("------ Stereo / Save / Quit -----")
        print("Press 'g' to toggle stereo windows.")
        print("Press 't' to capture images.")
        print("Press 'q' to quit.")
        print("Press 'c' to save current clicked ground point.")
        print(f"Clicked-point depth comparisons are logged to: {self.depth_compare_csv}")
        print(f"Detection accuracy (vs sim ground truth) is logged to: {self.detection_accuracy_csv}")
        print(f"True fire outlines over time are logged to: {self.true_outlines_jsonl}")
        print(f"Forecasts are logged to: {self.forecasts_jsonl}")
        print(f"Tracking accuracy (vs sim ground truth) is logged to: {self.tracking_accuracy_csv}")

    def _init_depth_compare_csv(self):
        if os.path.exists(self.depth_compare_csv) and os.path.getsize(self.depth_compare_csv) > 0:
            return
        with open(self.depth_compare_csv, "w", newline="", encoding="utf-8") as csv_file:
            writer = csv.writer(csv_file)
            writer.writerow(
                [
                    "timestamp_unix",
                    "frame",
                    "pixel_x",
                    "pixel_y",
                    "estimated_range_m",
                    "true_range_m",
                    "abs_error_m",
                    "rel_error_pct",
                    "eye_x",
                    "eye_y",
                    "eye_z",
                    "hit_x",
                    "hit_y",
                    "hit_z",
                    "hit_body_id",
                ]
            )

    def _init_detection_accuracy_csv(self):
        if os.path.exists(self.detection_accuracy_csv) and os.path.getsize(self.detection_accuracy_csv) > 0:
            return
        with open(self.detection_accuracy_csv, "w", newline="", encoding="utf-8") as csv_file:
            writer = csv.writer(csv_file)
            writer.writerow(
                [
                    "timestamp_unix",
                    "frame",
                    "true_fire_visible",
                    "visible_fire_names",
                    "yolo_fire_detected",
                    "yolo_fire_count",
                    "yolo_max_conf",
                    "outcome",
                ]
            )

    def _init_tracking_accuracy_csv(self):
        if os.path.exists(self.tracking_accuracy_csv) and os.path.getsize(self.tracking_accuracy_csv) > 0:
            return
        with open(self.tracking_accuracy_csv, "w", newline="", encoding="utf-8") as csv_file:
            writer = csv.writer(csv_file)
            writer.writerow(
                [
                    "timestamp_unix",
                    "gt_name",
                    "gt_center_x",
                    "gt_center_y",
                    "gt_radius_m",
                    "track_id",
                    "hits",
                    "confirmed",
                    "confidence",
                    "age_s",
                    "centroid_x",
                    "centroid_y",
                    "center_distance_m",
                    "position_error_m",
                ]
            )

    def compute_range_from_depth(self, depth_z, px, py):
        if not np.isfinite(depth_z):
            return np.nan
        ray_cam = pixel_to_camera_ray(px, py, self.fx, self.fy, self.cx, self.cy)
        if ray_cam[2] <= 1e-6:
            return np.nan
        return float(depth_z / ray_cam[2])

    def get_true_range_at_pixel(self, px, py):
        if self.current_left_depth_m is None or self.current_left_fire_ids is None:
            return np.nan, None, -1
        if px < 0 or py < 0 or px >= self.width or py >= self.height:
            return np.nan, None, -1

        depth_z = float(self.current_left_depth_m[py, px])
        if not np.isfinite(depth_z) or depth_z <= 0.0:
            return np.nan, None, -1

        ray_cam = pixel_to_camera_ray(px, py, self.fx, self.fy, self.cx, self.cy)
        if ray_cam[2] <= 1e-6:
            return np.nan, None, -1
        true_range_m = float(depth_z / ray_cam[2])

        ray_world = camera_ray_to_world(ray_cam, self.current_left_eye, self.current_left_target, self.cam_up)
        hit_pos = self.current_left_eye + ray_world * true_range_m

        return true_range_m, hit_pos, int(self.current_left_fire_ids[py, px])

    def build_clicked_comparison(self, pred_range_m, eye_pos, frame_i, px, py):
        if not np.isfinite(pred_range_m):
            return None
        true_range_m, hit_pos, hit_body_id = self.get_true_range_at_pixel(px, py)
        if not np.isfinite(true_range_m):
            return None
        abs_error_m = abs(pred_range_m - true_range_m)
        rel_error_pct = (abs_error_m / max(true_range_m, 1e-6)) * 100.0
        self.clicked_abs_errors_m.append(abs_error_m)
        self.clicked_rel_errors_pct.append(rel_error_pct)
        return {
            "timestamp_unix": time.time(),
            "frame": frame_i,
            "pixel_x": int(px),
            "pixel_y": int(py),
            "estimated_range_m": float(pred_range_m),
            "true_range_m": true_range_m,
            "abs_error_m": abs_error_m,
            "rel_error_pct": float(rel_error_pct),
            "eye_x": float(eye_pos[0]),
            "eye_y": float(eye_pos[1]),
            "eye_z": float(eye_pos[2]),
            "hit_x": float(hit_pos[0]),
            "hit_y": float(hit_pos[1]),
            "hit_z": float(hit_pos[2]),
            "hit_body_id": hit_body_id,
        }

    def append_clicked_comparison_to_csv(self, row):
        with open(self.depth_compare_csv, "a", newline="", encoding="utf-8") as csv_file:
            writer = csv.writer(csv_file)
            writer.writerow(
                [
                    f"{row['timestamp_unix']:.6f}",
                    row["frame"],
                    row["pixel_x"],
                    row["pixel_y"],
                    f"{row['estimated_range_m']:.6f}",
                    f"{row['true_range_m']:.6f}",
                    f"{row['abs_error_m']:.6f}",
                    f"{row['rel_error_pct']:.4f}",
                    f"{row['eye_x']:.6f}",
                    f"{row['eye_y']:.6f}",
                    f"{row['eye_z']:.6f}",
                    f"{row['hit_x']:.6f}",
                    f"{row['hit_y']:.6f}",
                    f"{row['hit_z']:.6f}",
                    row["hit_body_id"],
                ]
            )

    def get_clicked_error_band(self, percentile=95):
        if len(self.clicked_abs_errors_m) < 20:
            return np.nan
        return float(np.percentile(np.array(self.clicked_abs_errors_m, dtype=np.float32), percentile))

    def log_detection_accuracy(self, detections, fire_ids, frame_i):
        """Compare YOLO's fire calls this frame against sim ground truth.

        A ground-truth fire counts as "visible" when its id shows
        up in the segmentation image (so occluded fires correctly don't
        count) with at least detection_visibility_px_threshold pixels --
        avoids counting a stray edge pixel as visible.
        """
        if not self.fire_ground_truth:
            return

        visible_names = []
        for gt in self.fire_ground_truth:
            count = int((fire_ids == gt["fire_id"]).sum())
            if count >= self.detection_visibility_px_threshold:
                visible_names.append(gt["name"])
        true_fire_visible = len(visible_names) > 0

        yolo_fire_dets = [d for d in detections if self.is_fire_detection(d["class_name"])]
        yolo_fire_detected = len(yolo_fire_dets) > 0
        yolo_max_conf = max((d["conf"] for d in yolo_fire_dets), default=0.0)

        if true_fire_visible and yolo_fire_detected:
            outcome = "TP"
        elif true_fire_visible and not yolo_fire_detected:
            outcome = "FN"
        elif not true_fire_visible and yolo_fire_detected:
            outcome = "FP"
        else:
            outcome = "TN"

        with open(self.detection_accuracy_csv, "a", newline="", encoding="utf-8") as csv_file:
            writer = csv.writer(csv_file)
            writer.writerow(
                [
                    f"{time.time():.6f}",
                    frame_i,
                    int(true_fire_visible),
                    ";".join(visible_names),
                    int(yolo_fire_detected),
                    len(yolo_fire_dets),
                    f"{yolo_max_conf:.4f}",
                    outcome,
                ]
            )

    def log_tracking_accuracy(self, timestamp_s):
        """Snapshot every fire_tracker track's position error vs its nearest
        ground-truth fire cluster, for later ID-switch / coverage / position
        error analysis (see generate_tracking_report.py)."""
        if not self.fire_ground_truth:
            return
        tracks = self.fire_tracker.get_active_tracks(timestamp_s, include_unconfirmed=True)
        if not tracks:
            return

        rows = []
        for track in tracks:
            centroid = track["centroid_xy"]
            best_gt = None
            best_dist = None
            for gt in self.fire_ground_truth:
                dist = float(np.linalg.norm(np.asarray(centroid) - np.asarray(gt["center_xy"])))
                if best_dist is None or dist < best_dist:
                    best_dist = dist
                    best_gt = gt
            position_error_m = max(0.0, best_dist - best_gt["radius_m"])
            confirmed = track["hits"] >= self.fire_tracker.min_hits
            rows.append(
                [
                    f"{timestamp_s:.6f}",
                    best_gt["name"],
                    f"{best_gt['center_xy'][0]:.4f}",
                    f"{best_gt['center_xy'][1]:.4f}",
                    f"{best_gt['radius_m']:.4f}",
                    track["track_id"],
                    track["hits"],
                    int(confirmed),
                    f"{track['confidence']:.4f}",
                    f"{track['age_s']:.4f}",
                    f"{centroid[0]:.4f}",
                    f"{centroid[1]:.4f}",
                    f"{best_dist:.4f}",
                    f"{position_error_m:.4f}",
                ]
            )

        with open(self.tracking_accuracy_csv, "a", newline="", encoding="utf-8") as csv_file:
            writer = csv.writer(csv_file)
            writer.writerows(rows)

    def make_depth_comparison_panel(self):
        panel_h, panel_w = 430, 640
        panel = np.full((panel_h, panel_w, 3), 22, dtype=np.uint8)
        cv2.putText(panel, "Depth Comparison", (20, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (200, 220, 255), 2)

        if self.last_clicked_comparison is None:
            cv2.putText(panel, "Click on Left Eye to start depth comparison...", (20, 72), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (180, 180, 180), 2)
            return panel

        c = self.last_clicked_comparison
        abs_errors = np.array(self.clicked_abs_errors_m, dtype=np.float32)
        mean_err = float(np.mean(abs_errors)) if len(abs_errors) else np.nan
        med_err = float(np.median(abs_errors)) if len(abs_errors) else np.nan
        p95_err = self.get_clicked_error_band(95)

        stats_lines = [
            f"Pixel: ({c['pixel_x']}, {c['pixel_y']}) | Hit body: {c['hit_body_id']}) | Drone height: {self.drone_height_m:.2f} m",
            f"Estimated range: {c['estimated_range_m']:.2f} m",
            f"True range:      {c['true_range_m']:.2f} m",
            f"Abs error:       {c['abs_error_m']:.2f} m",
            f"Rel error:       {c['rel_error_pct']:.1f} %",
            f"Samples: {len(self.clicked_abs_errors_m)} | Mean: {mean_err:.2f} | Median: {med_err:.2f} | P95: {p95_err:.2f}",
        ]
        y = 72
        for line in stats_lines:
            cv2.putText(panel, line, (20, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (235, 235, 235), 1)
            y += 26

        def draw_trend(series, x0, y0, w, h, title, unit, color):
            cv2.rectangle(panel, (x0, y0), (x0 + w, y0 + h), (120, 120, 120), 1)
            tail = np.array(series, dtype=np.float32)[-200:]
            if len(tail) < 2:
                cv2.putText(panel, f"{title}: not enough samples", (x0 + 8, y0 + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (140, 140, 140), 1)
                return

            y_max = max(1.0, float(np.percentile(tail, 95)) * 1.2, float(np.max(tail)))
            prev = None
            for i, value in enumerate(tail):
                x = x0 + int((i / (len(tail) - 1)) * (w - 1))
                y_plot = y0 + h - 1 - int((min(float(value), y_max) / y_max) * (h - 1))
                point = (x, y_plot)
                if prev is not None:
                    cv2.line(panel, prev, point, color, 2)
                prev = point
            cv2.putText(
                panel,
                f"{title} (last {len(tail)}), y-max {y_max:.1f} {unit}",
                (x0 + 8, y0 + 18),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (180, 180, 180),
                1,
            )

        x0 = 20
        y0 = y + 8
        w = panel_w - 40
        chart_gap = 12
        available_h = max(120, panel_h - y0 - 18)
        chart_h = max(55, int((available_h - chart_gap) / 2))
        y1 = y0 + chart_h + chart_gap

        draw_trend(self.clicked_abs_errors_m, x0, y0, w, chart_h, "Abs error trend", "m", (40, 210, 80))
        draw_trend(self.clicked_rel_errors_pct, x0, y1, w, chart_h, "Rel error trend", "%", (70, 180, 255))

        return panel

    def on_mouse(self, event, x, y, flags, param):
        del flags, param
        if event == cv2.EVENT_LBUTTONDOWN:
            self.pending_click_point = (x, y)
            print(f"Clicked pixel: ({x}, {y})")

    def read_keys(self):
        """Codes of the keys pressed since the last frame, and the click if there was one."""
        if self.dashboard is None:
            return [cv2.waitKey(1) & 0xFF]
        click = self.dashboard.take_click()
        if click is not None:
            self.on_mouse(cv2.EVENT_LBUTTONDOWN, int(click[0] * self.width), int(click[1] * self.height), 0, None)
        return [ord(k) for k in self.dashboard.take_keys()] or [NO_KEY]

    def dashboard_state(self, detections, fire_polygons, dry_geojson, fire_geojson, view_xy, now):
        """Everything the page shows for this frame. Positions are (x, y) in metres, x east and y north."""
        to_xy = self.fire_tracker.lonlat_converter()

        def rounded(ring):
            return [[round(float(p[0]), 1), round(float(p[1]), 1)] for p in ring]

        def mapped(geojson):
            return [{"id": f["properties"]["track_id"], "confidence": f["properties"]["confidence"],
                     "outline": rounded(to_xy(p) for p in f["geometry"]["coordinates"][0][:-1])}
                    for f in geojson["features"] if f["geometry"]["type"] == "Polygon"]

        with self._prediction_lock:
            forecast, weather, forecast_at = (
                self._latest_prediction_geojson, self._latest_weather_block, self._latest_prediction_at)
        fires = mapped(fire_geojson)
        ahead = {}
        for f in forecast["features"]:
            horizon = ahead.setdefault(f["properties"]["horizon_min"], {"outlines": [], "speed_factors": []})
            horizon["outlines"].append(rounded(to_xy(p) for p in f["geometry"]["coordinates"][0][:-1]))
            horizon["speed_factors"].append(f["properties"]["speed_factor"])
        horizons = []
        for minutes, horizon in sorted(ahead.items()):
            area_m2, outlines = _merged(horizon["outlines"])
            horizons.append({"minutes": minutes, "area_m2": area_m2, "outlines": outlines,
                             "speed_factor": max(horizon["speed_factors"])})
        errors = np.array(self.clicked_abs_errors_m, dtype=np.float32)
        ground = self.clicked_ground_point
        return {
            "phase": "running",
            "fires_burning_s": now - self._fires_lit_at,
            "frames_per_s": self._frames_per_s,
            "detector": "failed" if self._detector_error else "ready" if self._detector_ready else "loading",
            "origin": {"lat": self.map_origin_lat, "lon": self.map_origin_lon},
            "map_half_size_m": self.terrain.half_size_m,
            "drone": {"xy": rounded([self.base_eye_pos])[0], "height_m": self.drone_height_m,
                      "target_xy": rounded([self.cam_target])[0], "view": rounded(view_xy or [])},
            "camera": {"width": self.width, "height": self.height},
            "detections": [{k: d[k] for k in ("x1", "y1", "x2", "y2", "conf", "class_name", "range_m")}
                           for d in detections],
            "seen_now": [rounded(d["polygon_xy"]) for d in fire_polygons],
            "fires": fires,
            "fire_area_m2": _merged(f["outline"] for f in fires)[0],
            "dry": mapped(dry_geojson),
            "forecast": {
                "age_s": now - forecast_at,
                "horizons": horizons,
            },
            "weather": weather,
            "true_outlines": [rounded(ring) for ring in self._true_outlines],
            "saved_points": rounded(p["world"] for p in self.saved_ground_points),
            "range_check": {
                "pixel": self.clicked_point,
                "ground_xy": None if ground is None else rounded([ground])[0],
                "stereo_m": _number(self.clicked_range_value),
                "true_m": _number(self.last_clicked_comparison and self.last_clicked_comparison["true_range_m"]),
                "errors_m": [round(float(e), 2) for e in errors[-60:]],
                "count": len(errors),
                "median_error_m": _number(np.median(errors)) if len(errors) else None,
            },
            "pictures_saved": self._pictures_saved,
        }

    def compute_camera_footprint(self, max_range_m=150.0):
        """Project the four image corners onto the ground plane, clipped to
        the detector's trusted horizon.

        Returns (footprint_xy, reliability). The previous version dropped
        corners whose rays hit the ground beyond ``4 × drone_height`` (≈72 m
        at default altitude). That left the polygon technically inside the
        camera's geometric view but well past the detector's reliable range
        (~40 m from there), so ``mark_misses`` decayed cells where a fire could easily
        exist but YOLO never had a chance to flag it.

        Now each corner is clipped to a ``max_xy`` horizontal cap: corners
        that would hit far ground are pulled in along their ray direction,
        and corners whose rays point above the horizon are projected to the
        same cap in the ray's XY direction. The resulting polygon stays
        tight to the area where "no detection" actually means "no fire".
        """
        corners_img = [
            (0, 0),
            (self.width - 1, 0),
            (self.width - 1, self.height - 1),
            (0, self.height - 1),
        ]
        eye_pos = self.current_left_eye
        target_pos = self.current_left_target
        # Matches the ranges seen in fire detections: ~40 m from 18 m up in the
        # PyBullet scene, ~150 m from high up in Unreal. The absolute cap keeps
        # high-altitude flights from re-expanding the over-decay zone.
        max_xy = min(2.5 * max(float(self.drone_height_m), 1.0), max_range_m)
        pts: list = []
        natural = 0
        for (u, v) in corners_img:
            ray_cam = pixel_to_camera_ray(u, v, self.fx, self.fy, self.cx, self.cy)
            ray_world = camera_ray_to_world(ray_cam, eye_pos, target_pos, self.cam_up)
            gnd = self.terrain.intersect_ray(eye_pos, ray_world)
            if gnd is not None:
                dx = float(gnd[0] - eye_pos[0])
                dy = float(gnd[1] - eye_pos[1])
                xy_dist = math.sqrt(dx * dx + dy * dy)
                if xy_dist <= max_xy:
                    pts.append((float(gnd[0]), float(gnd[1])))
                    natural += 1
                    continue
                scale = max_xy / xy_dist
                pts.append((float(eye_pos[0]) + dx * scale, float(eye_pos[1]) + dy * scale))
                continue
            # Ray points to or above the horizon: anchor the corner at the
            # cap along the ray's horizontal direction instead of dropping.
            ray_xy_norm = math.sqrt(float(ray_world[0]) ** 2 + float(ray_world[1]) ** 2)
            if ray_xy_norm < 1e-6:
                continue
            pts.append((
                float(eye_pos[0]) + float(ray_world[0]) / ray_xy_norm * max_xy,
                float(eye_pos[1]) + float(ray_world[1]) / ray_xy_norm * max_xy,
            ))
        if len(pts) < 3:
            return None, 0.0
        # Natural ground hits inside the cap are full-weight; clamped
        # corners (clipped or sky-projected) get half-weight because they
        # represent the trust horizon, not measured ground.
        reliability = (natural + (len(pts) - natural) * 0.5) / 4.0
        return pts, reliability

    def project_bbox_corners_via_stereo(self, depth_m, x1, y1, x2, y2):
        corners_img = [
            (x1, y1),
            (x2, y1),
            (x2, y2),
            (x1, y2),
        ]
        eye_pos = self.current_left_eye
        target_pos = self.current_left_target
        world_pts = []
        for (u, v) in corners_img:
            z = self.stereo_processor.patch_median_depth(depth_m, int(u), int(v), half_size=6)
            if not np.isfinite(z) or z <= 0.0:
                world_pts.append(None)
                continue
            ray_cam = pixel_to_camera_ray(u, v, self.fx, self.fy, self.cx, self.cy)
            if ray_cam[2] <= 1e-6:
                world_pts.append(None)
                continue
            range_m = float(z / ray_cam[2])
            ray_world = camera_ray_to_world(ray_cam, eye_pos, target_pos, self.cam_up)
            pt = eye_pos + ray_world * range_m
            world_pts.append((float(pt[0]), float(pt[1])))
        return world_pts

    def project_bbox_corners_to_ground(self, x1, y1, x2, y2):
        corners_img = [
            (x1, y1),
            (x2, y1),
            (x2, y2),
            (x1, y2),
        ]
        ground_pts = []
        eye_pos = self.current_left_eye
        target_pos = self.current_left_target
        for (u, v) in corners_img:
            ray_cam = pixel_to_camera_ray(u, v, self.fx, self.fy, self.cx, self.cy)
            ray_world = camera_ray_to_world(ray_cam, eye_pos, target_pos, self.cam_up)
            ground_pt = self.terrain.intersect_ray(eye_pos, ray_world)
            ground_pts.append(ground_pt)
        return ground_pts

    @staticmethod
    def is_fire_detection(class_name: str) -> bool:
        return "fire" in str(class_name).lower()

    @staticmethod
    def is_dry_detection(class_name: str) -> bool:
        return "dry" in str(class_name).lower()

    def estimate_range_from_bbox_edges(self, depth_m, x1, y1, x2, y2):
        edge_points = [
            (x1, y1),
            (x2, y1),
            (x1, y2),
            (x2, y2),
            ((x1 + x2) // 2, y1),
            ((x1 + x2) // 2, y2),
            (x1, (y1 + y2) // 2),
            (x2, (y1 + y2) // 2),
        ]
        ranges = []
        for px, py in edge_points:
            z = self.stereo_processor.patch_median_depth(depth_m, int(px), int(py), half_size=6)
            r = self.compute_range_from_depth(z, int(px), int(py))
            if np.isfinite(r):
                ranges.append(r)
        if not ranges:
            return np.nan
        return float(np.median(np.array(ranges, dtype=np.float32)))

    def _apply_origin_command(self) -> None:
        """If serve_map.py has written a new /origin command, re-anchor the map.

        The sim world (drone XY, fire sources, detector) is untouched — only
        the lat/lon projection shifts, so every fire and the drone marker
        teleport on the Leaflet map while the simulation continues normally.
        """
        try:
            with open(self._origin_command_path, "r", encoding="utf-8") as f:
                cmd = json.load(f)
            seq = int(cmd.get("seq", -1))
            if seq <= self._origin_command_seq:
                return
            lat = float(cmd["lat"])
            lon = float(cmd["lon"])
        except (FileNotFoundError, ValueError, KeyError, TypeError, json.JSONDecodeError):
            return

        self._origin_command_seq = seq
        self.map_origin_lat = lat
        self.map_origin_lon = lon
        # Trackers cache cos(lat) for meters-per-degree-lon — keep both in sync.
        meters_per_deg_lon = 111_111.0 * max(0.1, math.cos(math.radians(lat)))
        for tracker in (self.fire_tracker, self.dry_tracker):
            tracker.origin_lat = lat
            tracker.origin_lon = lon
            tracker._meters_per_deg_lon = meters_per_deg_lon
        # Force the next prediction tick to re-fetch weather/terrain at the
        # new lat/lon instead of waiting for the 15 s interval to elapse,
        # and drop the previous location's predicted polygons / weather so
        # the GUI doesn't show stale data while the new tick is in flight.
        self._last_prediction_at = 0.0
        self.spread_observer.reset()
        with self._prediction_lock:
            self._latest_prediction_geojson = {"type": "FeatureCollection", "features": []}
            self._latest_weather_block = None
        print(f"[origin] relocated to {cmd.get('name', '?')} ({lat:.4f}, {lon:.4f})", flush=True)

    def update_fire_map(self, fire_polygons, dry_polygons, footprint_xy, frame_weight, timestamp_s, view_xy):
        self._apply_origin_command()
        self.fire_tracker.update(fire_polygons, timestamp_s)
        self.dry_tracker.update(dry_polygons, timestamp_s)
        fire_det_polys = [d["polygon_xy"] for d in fire_polygons if d.get("polygon_xy")]
        dry_det_polys = [d["polygon_xy"] for d in dry_polygons if d.get("polygon_xy")]
        self.fire_tracker.mark_misses(footprint_xy, frame_weight, timestamp_s, fire_det_polys)
        self.dry_tracker.mark_misses(footprint_xy, frame_weight, timestamp_s, dry_det_polys)
        if timestamp_s - self._last_fire_map_write < self._fire_map_interval_s:
            return

        self.log_tracking_accuracy(timestamp_s)

        drone_lon, drone_lat = self.fire_tracker.world_xy_to_lonlat((self.base_eye_pos[0], self.base_eye_pos[1]))

        fire_geojson = self.fire_tracker.to_geojson(timestamp_s)
        dry_geojson = self.dry_tracker.to_geojson(timestamp_s)

        view = [self.fire_tracker.world_xy_to_lonlat(xy) for xy in (view_xy or [])]
        self.spread_observer.add(fire_geojson, view, timestamp_s)
        self._maybe_kick_prediction(fire_geojson, dry_geojson, timestamp_s)
        with self._prediction_lock:
            predicted_geojson = self._latest_prediction_geojson
            weather_block = self._latest_weather_block

        state = {
            "geojson": fire_geojson,
            "fire_geojson": fire_geojson,
            "dry_geojson": dry_geojson,
            "predicted_geojson": predicted_geojson,
            "weather": weather_block,
            "drone": {"lat": float(drone_lat), "lon": float(drone_lon)},
        }
        state_path = os.path.join(self.paths.root_dir, "fire_state.json")
        with open(state_path, "w", encoding="utf-8") as f:
            json.dump(state, f)

        self._last_fire_map_write = timestamp_s

    def _maybe_kick_prediction(self, fire_geojson, dry_geojson, timestamp_s):
        if not fire_geojson.get("features"):
            with self._prediction_lock:
                self._latest_prediction_geojson = {"type": "FeatureCollection", "features": []}
            return
        if timestamp_s - self._last_prediction_at < self._prediction_interval_s:
            return
        if self._prediction_thread is not None and self._prediction_thread.is_alive():
            return
        self._last_prediction_at = timestamp_s
        fire_snapshot = {"type": "FeatureCollection", "features": list(fire_geojson["features"])}
        dry_snapshot = {"type": "FeatureCollection", "features": list(dry_geojson.get("features", []))}
        self._prediction_thread = threading.Thread(
            target=self._run_prediction,
            args=(fire_snapshot, dry_snapshot, self.spread_observer.freeze(), timestamp_s,
                  self.fire_tracker.lonlat_converter()),
            daemon=True,
        )
        self._prediction_thread.start()

    def _run_prediction(self, fire_geojson, dry_geojson, observer, timestamp_s, lonlat_to_xy):
        try:
            predicted = self.prediction_engine.predict(
                fire_geojson,
                horizons_min=self.prediction_horizons_min,
                dry_geojson=dry_geojson if dry_geojson.get("features") else None,
                observer=observer,
            )
            append_forecast(self.forecasts_jsonl, timestamp_s, fire_geojson, predicted, lonlat_to_xy)
            fuel, weather, _terrain, spread = self.prediction_engine.diagnose(self.map_origin_lat, self.map_origin_lon)
            weather_block = {
                "temperature_c": float(weather.temperature_c),
                "relative_humidity_pct": float(weather.relative_humidity_pct),
                "wind_speed_10m_ms": float(weather.wind_speed_10m_ms),
                "wind_direction_10m_deg": float(weather.wind_direction_10m_deg),
                "timestamp_iso": str(weather.timestamp_iso),
                "fuel_code": fuel.code,
                "one_hour_fuel_moisture_pct": float(spread.one_hour_fuel_moisture_pct),
                "rate_of_spread_m_per_min": float(spread.rate_of_spread_ms * 60.0),
                "head_direction_deg": (None if not math.isfinite(spread.direction_of_max_spread_deg)
                                       else float(spread.direction_of_max_spread_deg)),
                "spread_supported": spread.rate_of_spread_ms > 1e-4,
            }
        except Exception as exc:
            print(f"[prediction] failed: {type(exc).__name__}: {exc}", flush=True)
            return
        with self._prediction_lock:
            self._latest_prediction_geojson = predicted
            self._latest_prediction_at = timestamp_s
            self._latest_weather_block = weather_block

    def process_click(self, debug_left, depth_m):
        if self.pending_click_point is not None:
            self.clicked_point = self.pending_click_point
            self.pending_click_point = None
            px, py = self.clicked_point
            z_click = self.stereo_processor.patch_median_depth(depth_m, px, py, half_size=8)
            self.clicked_depth_value = z_click
            click_range_m = self.compute_range_from_depth(z_click, px, py)
            self.clicked_range_value = click_range_m
            comparison = self.build_clicked_comparison(click_range_m, self.current_left_eye, self.frame_i, px, py)
            if comparison is not None:
                self.last_clicked_comparison = comparison
                self.append_clicked_comparison_to_csv(comparison)
            self.clicked_error_band_value = self.get_clicked_error_band(percentile=95)

            ray_cam = pixel_to_camera_ray(px, py, self.fx, self.fy, self.cx, self.cy)
            ray_world = camera_ray_to_world(ray_cam, self.current_left_eye, self.current_left_target, self.cam_up)
            ground_pt = self.terrain.intersect_ray(self.current_left_eye, ray_world)
            self.clicked_ground_point = ground_pt

            if self.clicked_ground_point is not None:
                print(
                    f"Clicked depth: {z_click:.2f} m" if np.isfinite(z_click) else "Clicked depth: nan",
                    f"| Ground point: ({self.clicked_ground_point[0]:.2f}, {ground_pt[1]:.2f}, {ground_pt[2]:.2f})",
                )

        if self.clicked_point is None:
            return

        px, py = self.clicked_point

        cv2.circle(debug_left, (px, py), 7, (0, 0, 255), -1)
        if np.isfinite(self.clicked_range_value):
            if np.isfinite(self.clicked_error_band_value):
                depth_label = f"{self.clicked_range_value:.2f} m ±{self.clicked_error_band_value:.1f}"
            else:
                depth_label = f"{self.clicked_range_value:.2f} m"
        else:
            depth_label = "nan"
        cv2.putText(debug_left, depth_label, (px + 10, py - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

        if self.clicked_ground_point is not None:
            ground_label = f"({self.clicked_ground_point[0]:.2f}, {self.clicked_ground_point[1]:.2f})"
            cv2.putText(
                debug_left,
                ground_label,
                (px + 10, py + 15),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 255),
                2,
            )

    def handle_movement(self, key):
        _, right, _ = get_camera_basis(self.base_eye_pos, self.cam_target, self.cam_up)
        forward = self.cam_target - self.base_eye_pos
        forward = np.array([forward[0], forward[1], 0.0], dtype=np.float32)
        if np.linalg.norm(forward) > 0:
            forward /= np.linalg.norm(forward)

        directions = {
            ord("w"): forward,
            ord("x"): -forward,
            ord("a"): -right,
            ord("d"): right,
            ord("r"): self.cam_up,
            ord("f"): -self.cam_up,
        }
        if key in directions:
            step = directions[key] * self.move_speed
            ground_before = self.terrain.height(*self.base_eye_pos[:2])
            self.base_eye_pos += step
            self.cam_target += step
            # Keep the height above the ground when flying over hills.
            climb = self.terrain.height(*self.base_eye_pos[:2]) - ground_before
            self.base_eye_pos[2] += climb
            self.cam_target[2] += climb
        self.drone_height_m = float(self.base_eye_pos[2] - self.terrain.height(*self.base_eye_pos[:2]))

    def handle_save(self, key, debug_left, img_right, depth_vis_u8, disp_vis_u8):
        if key != ord("t"):
            if self.verbose:
                cv2.setWindowTitle(self.left_window_name, self.left_window_name)
            return

        l_filename = os.path.join(self.paths.captured_images_dir, f"rect_left_{self.img_counter}.png")
        r_filename = os.path.join(self.paths.captured_images_dir, f"rect_right_{self.img_counter}.png")
        d_filename = os.path.join(self.paths.captured_images_dir, f"depth_vis_{self.img_counter}.png")
        s_filename = os.path.join(self.paths.captured_images_dir, f"disp_vis_{self.img_counter}.png")

        cv2.imwrite(l_filename, debug_left)
        cv2.imwrite(r_filename, img_right)
        cv2.imwrite(d_filename, depth_vis_u8)
        cv2.imwrite(s_filename, disp_vis_u8)

        print(f"!!! SUCCESS !!! Saved set {self.img_counter}")
        print("Left :", l_filename)
        print("Right:", r_filename)
        print("Depth:", d_filename)
        print("Disp :", s_filename)
        if self.verbose:
            cv2.setWindowTitle(self.left_window_name, "SAVED! - SAVED! - SAVED!")
        self.img_counter += 1
        self._pictures_saved += 1

    def run(self):
        if self.verbose:
            self._run()
            return
        self.dashboard = Dashboard()
        print(f"[startup] Lustra's window: {self.dashboard.url}", flush=True)
        self.dashboard.open_browser()
        self.dashboard.publish({"phase": "starting", "message": "Connecting to Unreal"})
        message = "Lustra stopped because of an error. The terminal has the details."
        try:
            self._run()
            message = "Lustra has stopped"
        finally:
            self.dashboard.close(message)
            self.dashboard = None

    def _run(self):
        print("[startup] Starting simulation...", flush=True)
        self.setup_simulation()
        print("[startup] World ready.", flush=True)
        self.print_controls()
        self._start_detector_loading()

        frame_started = time.monotonic()
        while True:
            now = time.monotonic()
            if self.frame_i > 1:
                rate = 1.0 / max(now - frame_started, 1e-3)
                self._frames_per_s = rate if self._frames_per_s is None else 0.9 * self._frames_per_s + 0.1 * rate
            frame_started = now

            keys = self.read_keys()
            for key in keys:
                self.handle_movement(key)

            if ord("g") in keys:
                self.show_stereo = not self.show_stereo

            self.update_fires(time.time())
            left_eye, _, left_target, _ = get_parallel_stereo_views(
                self.base_eye_pos, self.cam_target, self.cam_up, self.baseline_m
            )
            self.current_left_eye = left_eye
            self.current_left_target = left_target
            frame = self.sim.capture(self.base_eye_pos, self.cam_target)
            img_right = frame.right_bgr

            disp_full, depth_m_full, _, disp_vis_u8_full, depth_vis_u8_full = self.stereo_processor.compute_depth_and_visuals(frame.left_bgr, img_right)

            crop = self.num_disp
            img_left = frame.left_bgr[:, crop:]
            disp = disp_full[:, crop:]
            depth_m = depth_m_full[:, crop:]
            disp_vis_u8 = disp_vis_u8_full[:, crop:]
            depth_vis_u8 = depth_vis_u8_full[:, crop:]
            valid_ratio = float(np.isfinite(depth_m).mean())
            self.current_left_depth_m = frame.left_depth_m[:, crop:]
            self.current_left_fire_ids = frame.left_fire_ids[:, crop:]

            if self.frame_i % 30 == 0:
                z_center = self.stereo_processor.patch_median_depth(depth_m, int(self.cx), int(self.cy), half_size=8)
                z_test1 = self.stereo_processor.patch_median_depth(depth_m, 320, 240, half_size=8)
                z_test2 = self.stereo_processor.patch_median_depth(depth_m, 380, 280, half_size=8)
                print(
                    "Depth center:",
                    z_center,
                    "| test1:",
                    z_test1,
                    "| test2:",
                    z_test2,
                    "| valid ratio:",
                    round(valid_ratio, 3),
                    "| eye:",
                    np.round(self.base_eye_pos, 2),
                    "| target:",
                    np.round(self.cam_target, 2),
                )

            self.frame_i += 1
            debug_left = img_left.copy()
            self.process_click(debug_left, depth_m)

            if self._detector_ready:
                detections = self.detector.detect(img_left, self.width, self.height, conf_thres=self.conf_threshold)
                self.log_detection_accuracy(detections, self.current_left_fire_ids, self.frame_i)
            else:
                detections = []
                if self._detector_error is not None and not self._detector_wait_printed:
                    print("[startup] Continuing without YOLO detections.", flush=True)
                    self._detector_wait_printed = True
                elif self._detector_error is None and not self._detector_wait_printed:
                    print("[startup] Waiting for YOLO to finish loading...", flush=True)
                    self._detector_wait_printed = True
            yolo_ground_polygons = []
            fire_polygons = []
            dry_polygons = []

            for det_i, det in enumerate(detections):
                x1, y1, x2, y2 = det["x1"], det["y1"], det["x2"], det["y2"]
                bx, by = det["cx"], det["cy"]
                conf = det["conf"]
                class_name = det["class_name"]

                ground_poly = self.project_bbox_corners_to_ground(x1, y1, x2, y2)
                yolo_ground_polygons.append(ground_poly)

                fire_range_m = self.estimate_range_from_bbox_edges(depth_m, x1, y1, x2, y2)
                det["range_m"] = _number(fire_range_m)
                if np.isfinite(fire_range_m):
                    label = f"{class_name} {conf:.2f} | {fire_range_m:.2f} m"
                else:
                    label = f"{class_name} {conf:.2f} | range=nan"

                cv2.rectangle(debug_left, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.circle(debug_left, (bx, by), 5, (0, 165, 255), -1)
                cv2.putText(
                    debug_left,
                    label,
                    (x1, max(20, y1 - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (0, 255, 0),
                    2,
                )

                if self.frame_i % 30 == 0:
                    print(
                        f"[YOLO] #{det_i} {class_name} conf={conf:.2f} "
                        f"bbox=({x1},{y1},{x2},{y2}) center=({bx},{by}) "
                        f"range={fire_range_m:.2f} m"
                        if np.isfinite(fire_range_m)
                        else f"[YOLO] #{det_i} {class_name} conf={conf:.2f} "
                        f"bbox=({x1},{y1},{x2},{y2}) center=({bx},{by}) range=nan"
                    )

                is_fire = self.is_fire_detection(class_name)
                is_dry = self.is_dry_detection(class_name)
                if is_fire or is_dry:
                    stereo_poly = self.project_bbox_corners_via_stereo(depth_m, x1, y1, x2, y2)
                    poly_xy = [pt for pt in stereo_poly if pt is not None]
                    # Fall back to ground-plane projection only if stereo lost too many corners
                    if len(poly_xy) < 3:
                        poly_xy = [(pt[0], pt[1]) for pt in ground_poly if pt is not None]
                    if len(poly_xy) >= 3:
                        entry = {"polygon_xy": poly_xy, "confidence": float(conf)}
                        if is_fire:
                            fire_polygons.append(entry)
                        else:
                            dry_polygons.append(entry)

            if ord("c") in keys:
                if self.clicked_ground_point is not None:
                    self.saved_ground_points.append(
                        {
                            "world": self.clicked_ground_point.copy(),
                            "depth": self.clicked_depth_value if self.clicked_depth_value is not None else np.nan,
                            "drone_eye": self.base_eye_pos.copy(),
                            "drone_target": self.cam_target.copy(),
                        }
                    )
                    print(
                        f"Saved point #{len(self.saved_ground_points)-1}: "
                        f"world=({self.clicked_ground_point[0]:.2f}, {self.clicked_ground_point[1]:.2f}, {self.clicked_ground_point[2]:.2f}), "
                        f"depth={self.clicked_depth_value:.2f} m"
                        if self.clicked_depth_value is not None and np.isfinite(self.clicked_depth_value)
                        else f"Saved point #{len(self.saved_ground_points)-1}: world=({self.clicked_ground_point[0]:.2f}, {self.clicked_ground_point[1]:.2f}, {self.clicked_ground_point[2]:.2f}), depth=nan"
                    )
                else:
                    print("No clicked ground point to save.")

            cv2.circle(debug_left, (int(self.cx), int(self.cy)), 5, (0, 255, 255), -1)
            cv2.circle(debug_left, (320, 240), 5, (255, 0, 255), -1)
            cv2.circle(debug_left, (380, 280), 5, (255, 255, 0), -1)

            footprint_xy, footprint_reliability = self.compute_camera_footprint()
            frame_weight = float(footprint_reliability) * float(valid_ratio)
            # Fires are detected and mapped beyond the decay cap, so the spread
            # observer needs the whole view to tell new fire from newly seen fire.
            view_xy, _ = self.compute_camera_footprint(max_range_m=math.inf)
            now = time.time()
            self.update_fire_map(
                fire_polygons,
                dry_polygons,
                footprint_xy,
                frame_weight,
                now,
                view_xy,
            )

            if self.verbose:
                topdown = draw_topdown_map(
                    drone_pos=self.base_eye_pos,
                    target_pos=self.cam_target,
                    saved_points=self.saved_ground_points,
                    clicked_ground_point=self.clicked_ground_point,
                    yolo_ground_polygons=yolo_ground_polygons,
                    map_size_px=800,
                    world_half_extent=120.0,
                    center_xy=(float(self.base_eye_pos[0]), float(self.base_eye_pos[1])),
                )
                self._show_clean_window(self.left_window_name, debug_left)
                cv2.setMouseCallback(self.left_window_name, self.on_mouse)
                self._show_clean_window("Right Eye (Shifted)", img_right)
                self._show_clean_window("Top-Down Map", topdown)
                self._show_clean_window("Depth Comparison", self.make_depth_comparison_panel())
            else:
                self.dashboard.publish(
                    self.dashboard_state(detections, fire_polygons, self.dry_tracker.to_geojson(now),
                                         self.fire_tracker.to_geojson(now), view_xy, now),
                    img_left)

            if self.verbose and self.show_stereo:
                self._show_clean_window("Disparity", disp_vis_u8)
                self._show_clean_window("Depth (0-80m, invalid=white)", depth_vis_u8)

            self.handle_save(ord("t") if ord("t") in keys else NO_KEY, debug_left, img_right, depth_vis_u8, disp_vis_u8)

            if ord("q") in keys:
                break

        self.sim.clear_fires()
        if self.verbose:
            cv2.destroyAllWindows()
