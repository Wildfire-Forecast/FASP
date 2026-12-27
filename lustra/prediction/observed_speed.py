"""Head speed and advancing edges of a fire, from the outlines the drone has mapped.

A mapped outline also grows when the drone simply sees more of a fire that was
already burning. Growth therefore only counts as spread when the ground the
head reached was in view earlier and was not burning then.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from typing import Callable, Deque, Dict, List, Optional, Sequence, Tuple

from shapely import contains_xy, distance, points
from shapely.geometry import MultiPoint, Polygon
from shapely.ops import unary_union

LonLat = Tuple[float, float]

_METERS_PER_DEG = math.pi * 6_371_000.0 / 180.0


def point_in_ring(lon: float, lat: float, ring_lonlat: Sequence[Sequence[float]]) -> bool:
    """Ray-casting point-in-polygon for a single ring."""
    inside = False
    n = len(ring_lonlat)
    j = n - 1
    for i in range(n):
        xi, yi = ring_lonlat[i][0], ring_lonlat[i][1]
        xj, yj = ring_lonlat[j][0], ring_lonlat[j][1]
        if (yi > lat) != (yj > lat):
            x_cross = (xj - xi) * (lat - yi) / (yj - yi + 1e-12) + xi
            if lon < x_cross:
                inside = not inside
        j = i
    return inside


def _local_metres(lon0: float, lat0: float) -> Callable[[Sequence[LonLat]], List[Tuple[float, float]]]:
    """Converter from (lon, lat) points to metres east and north of ``(lon0, lat0)``."""
    lon_scale = max(0.1, math.cos(math.radians(lat0))) * _METERS_PER_DEG
    return lambda ring: [((lon - lon0) * lon_scale, (lat - lat0) * _METERS_PER_DEG) for lon, lat in ring]


def _densify(ring: Sequence[LonLat], step_m: float) -> List[LonLat]:
    """The ring's vertices, with extra points so that neighbours are at most ``step_m`` apart."""
    dense: List[LonLat] = []
    for a, b in zip(ring, list(ring[1:]) + [ring[0]]):
        length_m = math.hypot((b[0] - a[0]) * math.cos(math.radians(a[1])), b[1] - a[1]) * _METERS_PER_DEG
        n = max(1, math.ceil(length_m / step_m))
        dense += [(a[0] + (b[0] - a[0]) * i / n, a[1] + (b[1] - a[1]) * i / n) for i in range(n)]
    return dense


@dataclass(frozen=True)
class _Snapshot:
    time_s: float
    rings: Dict[int, List[List[LonLat]]]
    footprint: List[LonLat]


def _rings_by_track(fire_geojson: Dict) -> Dict[int, List[List[LonLat]]]:
    rings: Dict[int, List[List[LonLat]]] = {}
    for feature in fire_geojson.get("features", []):
        geometry = feature.get("geometry") or {}
        if geometry.get("type") == "Polygon" and geometry.get("coordinates"):
            track_id = int(feature.get("properties", {}).get("track_id", 0))
            rings.setdefault(track_id, []).append([(float(p[0]), float(p[1])) for p in geometry["coordinates"][0]])
    return rings


class SpreadObserver:
    """Keeps recent fire outlines and measures how fast each head advances.

    The defaults ask for at least 20 s and 5 m of growth, so detection jitter
    of a metre or two does not pass for spread. Edges are compared over the
    longer ``edge_window_s`` and only once watched for ``min_edge_watch_s``,
    because flanks advance slowly and would look still at first.
    """

    def __init__(self, *, window_s: float = 120.0, min_elapsed_s: float = 20.0, min_advance_m: float = 5.0,
                 snapshot_interval_s: float = 5.0, max_speed_ms: float = 6.0,
                 edge_window_s: float = 600.0, min_edge_watch_s: float = 180.0, edge_margin_m: float = 10.0) -> None:
        self.window_s = float(window_s)
        self.min_elapsed_s = float(min_elapsed_s)
        self.min_advance_m = float(min_advance_m)
        self.snapshot_interval_s = float(snapshot_interval_s)
        self.max_speed_ms = float(max_speed_ms)
        self.edge_window_s = float(edge_window_s)
        self.min_edge_watch_s = float(min_edge_watch_s)
        self.edge_margin_m = float(edge_margin_m)
        self._snapshots: Deque[_Snapshot] = deque()

    def reset(self) -> None:
        self._snapshots = deque()

    def add(self, fire_geojson: Dict, footprint_lonlat: Sequence[Sequence[float]], time_s: float) -> None:
        """Record the current outlines and the ground the camera sees right now."""
        if self._snapshots and time_s - self._snapshots[-1].time_s < self.snapshot_interval_s:
            return
        footprint = [(float(p[0]), float(p[1])) for p in footprint_lonlat]
        self._snapshots.append(_Snapshot(float(time_s), _rings_by_track(fire_geojson), footprint))
        while time_s - self._snapshots[0].time_s > max(self.window_s, self.edge_window_s):
            self._snapshots.popleft()

    def freeze(self) -> "SpreadObserver":
        """Copy for use on another thread while this one keeps recording."""
        copy = SpreadObserver(window_s=self.window_s, min_elapsed_s=self.min_elapsed_s,
                              min_advance_m=self.min_advance_m, snapshot_interval_s=self.snapshot_interval_s,
                              max_speed_ms=self.max_speed_ms, edge_window_s=self.edge_window_s,
                              min_edge_watch_s=self.min_edge_watch_s, edge_margin_m=self.edge_margin_m)
        copy._snapshots = deque(self._snapshots)
        return copy

    def head_speed_ms(self, track_id: int, heading_deg: float) -> Optional[float]:
        """Speed of the outline's leading edge along ``heading_deg``, or None without solid evidence.

        The leading edge is the part of the outline within ``min_advance_m`` of
        the furthest point. The speed comes from its furthest point that was in
        view earlier, on ground that was not burning then.
        """
        if not self._snapshots or not math.isfinite(heading_deg):
            return None
        latest = self._snapshots[-1]
        if track_id not in latest.rings:
            return None
        east, north = math.sin(math.radians(heading_deg)), math.cos(math.radians(heading_deg))
        lon_scale = max(0.1, math.cos(math.radians(latest.rings[track_id][0][0][1])))

        def along(p: LonLat) -> float:
            return (p[0] * lon_scale * east + p[1] * north) * _METERS_PER_DEG

        lon0, lat0 = latest.rings[track_id][0][0]
        to_m = _local_metres(lon0, lat0)
        head_along = max(along(p) for ring in latest.rings[track_id] for p in ring)
        # Any part of the leading edge will do: on a wide front, one end is often out of view.
        front = [p for ring in latest.rings[track_id] for p in _densify(ring, self.min_advance_m)
                 if along(p) > head_along - self.min_advance_m]
        front_x, front_y = zip(*to_m(front))
        for old in self._snapshots:  # oldest first: the longest baseline is the least noisy
            elapsed = latest.time_s - old.time_s
            if elapsed > self.window_s:
                continue
            if elapsed < self.min_elapsed_s:
                return None
            if track_id not in old.rings or len(old.footprint) < 3:
                continue
            burnt = unary_union([Polygon(to_m(r)).buffer(0) for rings in old.rings.values() for r in rings if len(r) >= 4])
            if contains_xy(burnt, front_x, front_y).any():
                continue  # the front stands where a fire was known to burn, so the head did not cross it
            in_view = contains_xy(Polygon(to_m(old.footprint)).buffer(0), front_x, front_y)
            if not in_view.any():
                continue
            old_head = max(along(p) for ring in old.rings[track_id] for p in ring)
            advance = max(along(p) for p, seen in zip(front, in_view) if seen) - old_head
            if advance >= self.min_advance_m:
                return min(advance / elapsed, self.max_speed_ms)
        return None

    def quiet_edge(self, track_id: int) -> Optional[Callable[[float, float], bool]]:
        """Test for edges that were watched and did not advance, or None if no edge was seen advancing.

        Each edge point is compared with the oldest outline that had it in view.
        It advanced if it lies at least ``min_advance_m`` outside that outline.
        Points within ``edge_margin_m`` of an advancing one count as advancing,
        and so do points not watched for long enough, since nothing is known of them.
        """
        if not self._snapshots or track_id not in self._snapshots[-1].rings:
            return None
        latest = self._snapshots[-1]
        lon0, lat0 = latest.rings[track_id][0][0]
        to_m = _local_metres(lon0, lat0)

        outline = unary_union([Polygon(to_m(r)).buffer(0) for r in latest.rings[track_id] if len(r) >= 4])
        if outline.is_empty:
            return None
        boundary = outline.boundary
        dense = boundary.segmentize(max(boundary.length / 1000.0, self.edge_margin_m / 4.0))
        xy = [c for line in getattr(dense, "geoms", [dense]) for c in line.coords]
        undecided = dict(enumerate(xy))
        advanced: List[Tuple[float, float]] = []
        still: List[Tuple[float, float]] = []
        for old in self._snapshots:
            if not undecided or latest.time_s - old.time_s < self.min_edge_watch_s:
                break
            if len(old.footprint) < 3:
                continue
            keys = list(undecided)
            px, py = zip(*(undecided[k] for k in keys))
            in_view = contains_xy(Polygon(to_m(old.footprint)).buffer(0), px, py)
            burnt = unary_union([Polygon(to_m(r)).buffer(0) for rings in old.rings.values() for r in rings if len(r) >= 4])
            if burnt.is_empty:
                gaps = [math.inf] * len(keys)
            else:
                gaps = distance(points(px, py), burnt)
            for k, seen, gap in zip(keys, in_view, gaps):
                if seen:
                    (advanced if gap >= self.min_advance_m else still).append(undecided.pop(k))
        if not advanced or not still:
            return None
        moving = MultiPoint(advanced + list(undecided.values()))
        quiet = [p for p, d in zip(still, distance(points(still), moving)) if d > self.edge_margin_m]
        if not quiet:
            return None
        quiet_points = MultiPoint(quiet)
        reach = max(self.edge_margin_m / 2.0, boundary.length / 1000.0)

        def is_quiet(latitude: float, longitude: float) -> bool:
            return bool(distance(points(*to_m([(longitude, latitude)])), quiet_points) <= reach)

        return is_quiet
