"""Head speed of a fire measured from the outlines the drone has mapped.

A mapped outline also grows when the drone simply sees more of a fire that was
already burning. Growth therefore only counts as spread when the ground the
head reached was in view earlier and was not burning then.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from typing import Deque, Dict, List, Optional, Sequence, Tuple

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
    of a metre or two does not pass for spread.
    """

    def __init__(self, *, window_s: float = 120.0, min_elapsed_s: float = 20.0, min_advance_m: float = 5.0,
                 snapshot_interval_s: float = 5.0, max_speed_ms: float = 6.0) -> None:
        self.window_s = float(window_s)
        self.min_elapsed_s = float(min_elapsed_s)
        self.min_advance_m = float(min_advance_m)
        self.snapshot_interval_s = float(snapshot_interval_s)
        self.max_speed_ms = float(max_speed_ms)
        self._snapshots: Deque[_Snapshot] = deque()

    def reset(self) -> None:
        self._snapshots = deque()

    def add(self, fire_geojson: Dict, footprint_lonlat: Sequence[Sequence[float]], time_s: float) -> None:
        """Record the current outlines and the ground the camera sees right now."""
        if self._snapshots and time_s - self._snapshots[-1].time_s < self.snapshot_interval_s:
            return
        footprint = [(float(p[0]), float(p[1])) for p in footprint_lonlat]
        self._snapshots.append(_Snapshot(float(time_s), _rings_by_track(fire_geojson), footprint))
        while time_s - self._snapshots[0].time_s > self.window_s:
            self._snapshots.popleft()

    def freeze(self) -> "SpreadObserver":
        """Copy for use on another thread while this one keeps recording."""
        copy = SpreadObserver(window_s=self.window_s, min_elapsed_s=self.min_elapsed_s,
                              min_advance_m=self.min_advance_m, snapshot_interval_s=self.snapshot_interval_s,
                              max_speed_ms=self.max_speed_ms)
        copy._snapshots = deque(self._snapshots)
        return copy

    def head_speed_ms(self, track_id: int, heading_deg: float) -> Optional[float]:
        """Speed of the outline's leading point along ``heading_deg``, or None without solid evidence."""
        if not self._snapshots or not math.isfinite(heading_deg):
            return None
        latest = self._snapshots[-1]
        if track_id not in latest.rings:
            return None
        east, north = math.sin(math.radians(heading_deg)), math.cos(math.radians(heading_deg))
        lon_scale = max(0.1, math.cos(math.radians(latest.rings[track_id][0][0][1])))

        def along(p: LonLat) -> float:
            return (p[0] * lon_scale * east + p[1] * north) * _METERS_PER_DEG

        head = max((p for ring in latest.rings[track_id] for p in ring), key=along)
        for old in self._snapshots:  # oldest first: the longest baseline is the least noisy
            elapsed = latest.time_s - old.time_s
            if elapsed < self.min_elapsed_s:
                return None
            if track_id not in old.rings or len(old.footprint) < 3 or not point_in_ring(*head, old.footprint):
                continue
            if any(point_in_ring(*head, ring) for rings in old.rings.values() for ring in rings):
                continue
            advance = along(head) - max(along(p) for ring in old.rings[track_id] for p in ring)
            if advance >= self.min_advance_m:
                return min(advance / elapsed, self.max_speed_ms)
        return None
