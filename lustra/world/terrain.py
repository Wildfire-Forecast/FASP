"""The real ground the simulation runs on: hills and forest south of Buca, Izmir.

Heights are relative to the ground at the origin, so (0, 0, 0) is still a point
on the ground. Everything that needs the ground (the Unreal level, the fires,
the drone, ray casting) reads it from here.
"""

from __future__ import annotations

import os
from functools import lru_cache
from typing import Callable, Optional

import cv2
import numpy as np

from ..prediction.terrain import TerrainSample, slope_and_aspect
from .settlement import Settlement, load_settlement

# Pine forest about 3.5 km south-west of the Dokuz Eylul University Tinaztepe campus.
ORIGIN_LAT, ORIGIN_LON = 38.3414, 27.1911
HALF_SIZE_M = 2048.0
CELL_M = 4.0
# Coarse surroundings, only there for the horizon.
FAR_HALF_SIZE_M = 12288.0
FAR_CELL_M = 64.0

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "izmir_map")

# Ground cover classes
BARE, GRASS, SHRUB, FOREST, BUILT = range(5)
_WORLDCOVER_CLASS = {10: SHRUB, 20: SHRUB, 30: GRASS, 40: GRASS, 50: BUILT, 60: BARE, 80: BARE, 90: GRASS}
MIN_TREE_HEIGHT_M = 3.0
# 8-bit red in photo.png above which open ground counts as bare. Dry grass reaches about 130.
BARE_RED = 135


class Terrain:
    """Grids are indexed [row, col] from the south-west corner: row grows northwards, col eastwards."""

    def __init__(self, heights_m: np.ndarray, canopy_m: np.ndarray, cover: np.ndarray, cell_m: float = CELL_M,
                 settlement: Optional[Settlement] = None):
        """Heights and the rest are given at the grid's points, cell_m apart, centred on the origin."""
        self.cell_m = float(cell_m)
        self.half_size_m = (heights_m.shape[0] - 1) * self.cell_m / 2.0
        self.canopy_m = canopy_m
        self.cover = cover
        self.settlement = settlement  # roads and buildings, if there are any
        self._heights = heights_m.astype(np.float64)
        self.origin_elevation_m = float(self._sample(0.0, 0.0))
        self._heights = self._heights - self.origin_elevation_m

    @property
    def heights_m(self) -> np.ndarray:
        return self._heights

    def height(self, x, y):
        """Ground height at (x, y). Outside the map, the height at its nearest edge."""
        result = self._sample(x, y)
        return float(result) if np.ndim(result) == 0 else result

    def _sample(self, x, y):
        last = self._heights.shape[0] - 1
        col = np.clip((np.asarray(x, dtype=np.float64) + self.half_size_m) / self.cell_m, 0, last)
        row = np.clip((np.asarray(y, dtype=np.float64) + self.half_size_m) / self.cell_m, 0, last)
        c, r = np.minimum(col.astype(int), last - 1), np.minimum(row.astype(int), last - 1)
        u, v = col - c, row - r
        h = self._heights
        # The level's ground mesh splits each cell along the same diagonal.
        sw, se, nw, ne = h[r, c], h[r, c + 1], h[r + 1, c], h[r + 1, c + 1]
        return np.where(u >= v, sw + u * (se - sw) + v * (ne - se), sw + v * (nw - sw) + u * (ne - nw))

    def cover_at(self, x, y):
        return self._nearest(self.cover, x, y)

    def canopy_at(self, x, y):
        return self._nearest(self.canopy_m, x, y)

    def _nearest(self, grid, x, y):
        last = grid.shape[0] - 1
        col = np.clip(np.rint((np.asarray(x) + self.half_size_m) / self.cell_m), 0, last).astype(int)
        row = np.clip(np.rint((np.asarray(y) + self.half_size_m) / self.cell_m), 0, last).astype(int)
        return grid[row, col]

    def intersect_ray(self, origin, direction, max_range_m: float = 3000.0) -> Optional[np.ndarray]:
        """First point where a ray from above the ground meets it, or None."""
        origin = np.asarray(origin, dtype=np.float64)
        direction = np.asarray(direction, dtype=np.float64)
        direction = direction / np.linalg.norm(direction)
        t = np.arange(0.0, max_range_m, self.cell_m / 2.0)
        points = origin + t[:, None] * direction
        clearance = points[:, 2] - self._sample(points[:, 0], points[:, 1])
        below = np.flatnonzero(clearance <= 0.0)
        if below.size == 0 or below[0] == 0:
            return None
        near, far = t[below[0] - 1], t[below[0]]
        for _ in range(20):
            middle = (near + far) / 2.0
            point = origin + middle * direction
            if point[2] > self._sample(point[0], point[1]):
                near = middle
            else:
                far = middle
        return origin + far * direction


class ForecastTerrain:
    """Slope and aspect for the forecast, from the ground the simulated fires burn on.

    Elevation maps of any real fire's surroundings exist, so the forecast may use
    this. It still doesn't see the vegetation or the simulated fires' speeds.
    """

    def __init__(self, terrain: Terrain, lonlat_to_xy: Callable, spacing_m: float = 30.0):
        self._terrain = terrain
        self._lonlat_to_xy = lonlat_to_xy
        self._spacing_m = spacing_m

    def get(self, latitude: float, longitude: float) -> TerrainSample:
        x, y = self._lonlat_to_xy(longitude, latitude)
        d, height = self._spacing_m, self._terrain.height
        slope_deg, aspect_deg = slope_and_aspect(height(x, y + d), height(x, y - d), height(x + d, y), height(x - d, y), d)
        return TerrainSample(latitude, longitude, height(x, y) + self._terrain.origin_elevation_m, slope_deg, aspect_deg)


def _read(name: str) -> np.ndarray:
    path = os.path.join(DATA_DIR, name)
    image = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if image is None:
        raise FileNotFoundError(f"Missing map data: {path}")
    return image[::-1]  # the files have north at the top


@lru_cache(maxsize=1)
def load_izmir() -> Terrain:
    canopy = _read("canopy_dm.png") / 10.0
    worldcover = _read("cover.png")
    cover = np.full(worldcover.shape, BARE, np.uint8)
    for code, name in _WORLDCOVER_CLASS.items():
        cover[worldcover == code] = name
    # The canopy heights are sharper than the cover map, so they decide where trees stand
    # and where the firebreaks through the forest are.
    cover[(canopy >= MIN_TREE_HEIGHT_M) & (cover != BUILT)] = FOREST
    cover[(worldcover == 10) & (canopy < 0.5)] = GRASS
    # Very bright ground without trees is bare soil.
    red = cv2.resize(_read("photo.png")[..., 2], cover.shape[::-1], interpolation=cv2.INTER_LINEAR)
    cover[(red > BARE_RED) & (cover == GRASS)] = BARE
    settlement = load_settlement(os.path.join(DATA_DIR, "settlement.json"), HALF_SIZE_M)
    line = np.arange(cover.shape[0]) * CELL_M - HALF_SIZE_M
    x, y = np.meshgrid(line, line)
    for paved in (False, True):
        cover[settlement.on_road(x, y, paved)] = BARE  # fire crosses roads, but slowly
    cover[settlement.on_building(x, y, margin_m=2.0)] = BUILT
    return Terrain(_read("elevation_dm.png") / 10.0, canopy, cover, settlement=settlement)


def flat(half_size_m: float = 400.0, cell_m: float = CELL_M, cover: int = GRASS) -> Terrain:
    """Level ground with one cover class, for tests."""
    n = int(round(2 * half_size_m / cell_m)) + 1
    return Terrain(np.zeros((n, n)), np.zeros((n, n)), np.full((n, n), cover, np.uint8), cell_m)
