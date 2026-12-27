"""Fire perimeter propagation.

Two algorithms are provided:

- :func:`propagate_huygens` (default): each perimeter vertex is treated as
  an ignition point that emits an Anderson (1983) elliptical wave. Every
  step burns the union of the ellipses swept along each edge, as in Finney
  (1998) FARSITE, so concave outlines stay concave.
- :func:`propagate` (Richards 1990): outward-normal march with timestep.
  Exposed for comparison and strongly time-varying weather.

The ignition-point ellipse has the rear focus at the vertex, semi-major
along the head-fire direction, and shape set by the local L/W ratio.
Polar form with focus at origin (head angle theta):

    R(theta) = R_max * (1 - e) / (1 - e * cos(theta))

with R(0)=R_max at the head and R(pi)=R_max*(1-e)/(1+e) at the back,
matching the Anderson (1983) head/back ratio.

References
----------
Anderson, H. E. (1983). RP INT-305.
Richards, G. D. (1990). Int. J. Numer. Methods Eng. 30, 1163-1179.
Finney, M. A. (1998). RP RMRS-RP-4 (FARSITE).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from shapely.geometry import MultiPoint, Polygon
from shapely.ops import unary_union

from lustra.prediction.rothermel import SpreadResult


_EARTH_RADIUS_M = 6_371_000.0

SpreadFn = Callable[[float, float], SpreadResult]
QuietEdgeFn = Callable[[float, float], bool]


@dataclass(frozen=True)
class PropagationConfig:
    timestep_s: float = 60.0
    target_vertex_spacing_m: float = 5.0
    max_vertex_spacing_m: float = 15.0
    min_vertex_spacing_m: float = 1.0
    max_vertices_per_polygon: int = 4000


@dataclass(frozen=True)
class PredictedPerimeter:
    track_id: int
    horizon_s: float
    ring_lonlat: List[Tuple[float, float]]
    area_m2: float


def propagate_huygens(
    initial_perimeter_lonlat: Sequence[Tuple[float, float]],
    *,
    track_id: int,
    horizons_s: Sequence[float],
    spread_fn: SpreadFn,
    speed_factor: Optional[Callable[[float, float], float]] = None,
    quiet_edge: Optional[QuietEdgeFn] = None,
    max_step_s: float = 300.0,
    samples_per_ellipse: int = 36,
    max_vertices: int = 200,
) -> List[PredictedPerimeter]:
    """Grow the perimeter in steps, re-reading fuel, weather and slope at each new front.

    ``speed_factor(start_s, end_s)`` scales every spread rate during a step.
    Edges where ``quiet_edge(lat, lon)`` is true do not spread. The
    result keeps bays and inlets of the outline; ground the fire fully
    encircles is reported as burnt.
    """
    horizons_sorted = sorted({float(h) for h in horizons_s if h > 0})
    ring = _close_ring(list(initial_perimeter_lonlat))
    if not horizons_sorted or len(ring) < 4:
        return []

    centroid_lon = float(np.mean([p[0] for p in ring[:-1]]))
    centroid_lat = float(np.mean([p[1] for p in ring[:-1]]))
    meters_per_deg_lat = math.pi * _EARTH_RADIUS_M / 180.0
    meters_per_deg_lon = meters_per_deg_lat * max(0.1, math.cos(math.radians(centroid_lat)))

    def xy_to_lonlat(x: float, y: float) -> Tuple[float, float]:
        return (centroid_lon + x / meters_per_deg_lon, centroid_lat + y / meters_per_deg_lat)

    seed = _solid(Polygon([((lon - centroid_lon) * meters_per_deg_lon, (lat - centroid_lat) * meters_per_deg_lat)
                           for lon, lat in ring]).buffer(0))
    if seed.is_empty:
        return []

    burnt, elapsed_s = seed, 0.0
    results: List[PredictedPerimeter] = []
    for horizon_s in horizons_sorted:
        n_steps = math.ceil((horizon_s - elapsed_s) / max_step_s)
        step_s = (horizon_s - elapsed_s) / n_steps
        for _ in range(n_steps):
            factor = speed_factor(elapsed_s, elapsed_s + step_s) if speed_factor is not None else 1.0
            burnt = _huygens_step(burnt, step_s * factor, xy_to_lonlat, spread_fn, quiet_edge,
                                  samples_per_ellipse, max_vertices)
            elapsed_s += step_s
        if burnt.area <= seed.area * 1.001:
            continue
        ring_lonlat = [xy_to_lonlat(x, y) for x, y in burnt.exterior.coords]
        results.append(PredictedPerimeter(track_id, float(horizon_s), ring_lonlat, float(burnt.area)))
    return results


def _huygens_step(burnt: Polygon, effective_s: float, xy_to_lonlat, spread_fn: SpreadFn,
                  quiet_edge: Optional[QuietEdgeFn], samples_per_ellipse: int, max_vertices: int) -> Polygon:
    """Union of the fire with the ellipses swept along each edge of its perimeter."""
    spacing = max(burnt.exterior.length / max_vertices, 1.0)
    outline = burnt.simplify(spacing / 10.0).exterior.segmentize(spacing)
    vertices = np.array(outline.coords, dtype=np.float64)[:-1]
    phi = np.linspace(0.0, 2.0 * math.pi, samples_per_ellipse, endpoint=False)
    waves: List[np.ndarray] = []
    for vertex in vertices:
        lon, lat = xy_to_lonlat(float(vertex[0]), float(vertex[1]))
        if quiet_edge is not None and quiet_edge(lat, lon):
            waves.append(vertex[None, :])
            continue
        s = spread_fn(lat, lon)
        if not math.isfinite(s.direction_of_max_spread_deg) or s.rate_of_spread_ms <= 0.0:
            waves.append(vertex[None, :])
            continue
        e = float(s.eccentricity)
        a = s.rate_of_spread_ms * effective_s / (1.0 + e)
        b = a * math.sqrt(max(1.0 - e * e, 0.0))
        head = math.radians(s.direction_of_max_spread_deg)
        head_unit = np.array([math.sin(head), math.cos(head)])
        side_unit = np.array([head_unit[1], -head_unit[0]])
        waves.append(vertex + a * e * head_unit
                     + np.outer(a * np.cos(phi), head_unit) + np.outer(b * np.sin(phi), side_unit))
    swept = [MultiPoint(np.vstack([waves[i - 1], waves[i]])).convex_hull for i in range(len(waves))]
    return _solid(unary_union([burnt, *swept]))


def _solid(shape) -> Polygon:
    """Largest polygon of a shape, with interior holes filled."""
    parts = [g for g in getattr(shape, "geoms", [shape]) if isinstance(g, Polygon) and not g.is_empty]
    return Polygon(max(parts, key=lambda g: g.area).exterior) if parts else Polygon()


def propagate(
    initial_perimeter_lonlat: Sequence[Tuple[float, float]],
    *,
    track_id: int,
    horizons_s: Sequence[float],
    spread_fn: SpreadFn,
    config: Optional[PropagationConfig] = None,
) -> List[PredictedPerimeter]:
    cfg = config or PropagationConfig()
    horizons_sorted = sorted({float(h) for h in horizons_s if h > 0})
    if not horizons_sorted:
        return []

    ring = _close_ring(list(initial_perimeter_lonlat))
    if len(ring) < 4:
        return []

    centroid_lon = float(np.mean([p[0] for p in ring[:-1]]))
    centroid_lat = float(np.mean([p[1] for p in ring[:-1]]))
    meters_per_deg_lat = math.pi * _EARTH_RADIUS_M / 180.0
    meters_per_deg_lon = meters_per_deg_lat * max(0.1, math.cos(math.radians(centroid_lat)))

    def lonlat_to_xy(lon, lat):
        return ((lon - centroid_lon) * meters_per_deg_lon, (lat - centroid_lat) * meters_per_deg_lat)

    def xy_to_lonlat(x, y):
        return (centroid_lon + x / meters_per_deg_lon, centroid_lat + y / meters_per_deg_lat)

    vertices_xy = np.array([lonlat_to_xy(lon, lat) for lon, lat in ring[:-1]], dtype=np.float64)
    vertices_xy = _resample_ring(vertices_xy, cfg)
    initial_area_m2 = _ring_area_m2(vertices_xy)

    results: List[PredictedPerimeter] = []
    elapsed_s = 0.0
    for horizon_s in horizons_sorted:
        while elapsed_s + cfg.timestep_s * 0.5 < horizon_s:
            dt = min(cfg.timestep_s, horizon_s - elapsed_s)
            vertices_xy = _advance_one_step(vertices_xy, dt, xy_to_lonlat, spread_fn)
            vertices_xy = _resample_ring(vertices_xy, cfg)
            elapsed_s += dt
            if vertices_xy.shape[0] < 4:
                break
        area_m2 = _ring_area_m2(vertices_xy)
        if area_m2 <= initial_area_m2 * 1.001:
            continue
        ring_lonlat = [xy_to_lonlat(float(x), float(y)) for x, y in vertices_xy]
        ring_lonlat.append(ring_lonlat[0])
        results.append(PredictedPerimeter(track_id, float(horizon_s), ring_lonlat, float(area_m2)))
    return results


def propagate_geojson(
    fire_geojson: Dict,
    *,
    horizons_s: Sequence[float],
    spread_fn: SpreadFn,
    config: Optional[PropagationConfig] = None,
    method: str = "huygens",
    speed_factor: Optional[Callable[[float, float], float]] = None,
    quiet_edge: Optional[QuietEdgeFn] = None,
) -> Dict:
    features = []
    for feature in fire_geojson.get("features", []):
        geometry = feature.get("geometry") or {}
        if geometry.get("type") != "Polygon":
            continue
        coords = geometry.get("coordinates") or []
        if not coords:
            continue
        outer_ring = coords[0]
        track_id = int(feature.get("properties", {}).get("track_id", 0))
        ring_lonlat = [(float(p[0]), float(p[1])) for p in outer_ring]
        if method == "huygens":
            predicted = propagate_huygens(ring_lonlat, track_id=track_id, horizons_s=horizons_s, spread_fn=spread_fn,
                                          speed_factor=speed_factor, quiet_edge=quiet_edge)
        else:
            predicted = propagate(ring_lonlat, track_id=track_id, horizons_s=horizons_s, spread_fn=spread_fn, config=config)
        for p in predicted:
            features.append({
                "type": "Feature",
                "properties": {
                    "track_id": p.track_id,
                    "horizon_s": p.horizon_s,
                    "horizon_min": round(p.horizon_s / 60.0, 2),
                    "area_m2": p.area_m2,
                },
                "geometry": {"type": "Polygon", "coordinates": [[list(pt) for pt in p.ring_lonlat]]},
            })
    return {"type": "FeatureCollection", "features": features}


def _close_ring(ring):
    if not ring:
        return ring
    if ring[0] != ring[-1]:
        ring = ring + [ring[0]]
    return ring


def _advance_one_step(vertices_xy, dt_s, xy_to_lonlat, spread_fn):
    n = vertices_xy.shape[0]
    new_xy = np.empty_like(vertices_xy)
    for i in range(n):
        prev_pt = vertices_xy[(i - 1) % n]
        curr_pt = vertices_xy[i]
        next_pt = vertices_xy[(i + 1) % n]
        tangent = next_pt - prev_pt
        tangent_norm = np.linalg.norm(tangent)
        if tangent_norm < 1e-9:
            new_xy[i] = curr_pt
            continue
        tangent /= tangent_norm
        normal = np.array([tangent[1], -tangent[0]], dtype=np.float64)
        lon, lat = xy_to_lonlat(float(curr_pt[0]), float(curr_pt[1]))
        spread = spread_fn(lat, lon)
        if not math.isfinite(spread.direction_of_max_spread_deg) or spread.rate_of_spread_ms <= 0.0:
            new_xy[i] = curr_pt
            continue
        head_rad = math.radians(spread.direction_of_max_spread_deg)
        head_vec = np.array([math.sin(head_rad), math.cos(head_rad)], dtype=np.float64)
        cos_theta = float(np.dot(normal, head_vec))
        e = float(spread.eccentricity)
        ros_max = float(spread.rate_of_spread_ms)
        denom = 1.0 - e * cos_theta
        ros_normal = ros_max if denom <= 1e-6 else ros_max * (1.0 - e) / denom
        ros_normal = max(ros_normal, 0.0)
        new_xy[i] = curr_pt + normal * (ros_normal * dt_s)
    return new_xy


def _resample_ring(vertices_xy, cfg):
    n = vertices_xy.shape[0]
    if n < 3:
        return vertices_xy
    resampled = []
    for i in range(n):
        a = vertices_xy[i]
        b = vertices_xy[(i + 1) % n]
        resampled.append(a)
        seg = b - a
        length = float(np.linalg.norm(seg))
        if length > cfg.max_vertex_spacing_m:
            n_inserts = int(math.ceil(length / cfg.target_vertex_spacing_m)) - 1
            for k in range(1, n_inserts + 1):
                t = k / (n_inserts + 1)
                resampled.append(a + t * seg)
    out = np.array(resampled, dtype=np.float64)
    if out.shape[0] <= 3:
        return out
    kept = [out[0]]
    for i in range(1, out.shape[0]):
        if float(np.linalg.norm(out[i] - kept[-1])) >= cfg.min_vertex_spacing_m:
            kept.append(out[i])
    if len(kept) > cfg.max_vertices_per_polygon:
        stride = math.ceil(len(kept) / cfg.max_vertices_per_polygon)
        kept = kept[::stride]
    return np.array(kept, dtype=np.float64)


def _ring_area_m2(vertices_xy):
    if vertices_xy.shape[0] < 3:
        return 0.0
    xs = vertices_xy[:, 0]
    ys = vertices_xy[:, 1]
    return 0.5 * abs(float(np.dot(xs, np.roll(ys, -1)) - np.dot(ys, np.roll(xs, -1))))
