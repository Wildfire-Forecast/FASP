"""The simulated fires: which flames burn when, and each fire's true outline.

Spreading fires deliberately share nothing with lustra.prediction. Scoring a
forecast against its own spread model would only show that the model agrees
with itself. Here the head speed comes from a rule of thumb fitted to observed
wildfires, and patchy ground makes the outline irregular.

References
----------
Cruz, M. G., Alexander, M. E. and Kilinc, M. (2022). Wildfire Rates of Spread in
    Grasslands under Critical Burning Conditions. Fire 5(2), 55. Fitted to
    10 m winds of 20 to 62 km/h, so it is a stretch at the default wind.
Alexander, M. E. (1985). Estimating the length-to-breadth ratio of elliptical
    forest fire patterns.
"""

from __future__ import annotations

import heapq
import math
import random
from dataclasses import dataclass
from typing import List, Sequence, Tuple

import cv2
import numpy as np

from .layout import GRID_RANGE, TILE_SIZE_M, WORLD_SEED, Flame, dry_ground, fire_layout

XY = Tuple[float, float]

CELL_M = 2.0
IGNITION_RADIUS_M = 4.0
# Grass counts as partly green, dirt patches as fully dry.
GREEN_GROUND_SPEED = 0.5


@dataclass(frozen=True)
class Wind:
    speed_10m_ms: float
    from_deg: float  # compass direction the wind blows from

    @property
    def toward_rad(self) -> float:
        """Direction the wind blows toward, counter-clockwise from east."""
        return math.radians(270.0 - self.from_deg)


@dataclass(frozen=True)
class FireTruth:
    """One fire at one moment. Rings are (x, y) in metres, without repeating the first point."""

    name: str
    area_m2: float
    center_xy: XY
    outlines: List[List[XY]]

    @property
    def radius_m(self) -> float:
        """Radius of the circle with the fire's area."""
        return math.sqrt(self.area_m2 / math.pi)


class StaticFires:
    """Fires that never change, as in the original PyBullet scene."""

    def __init__(self, specs, seed: int = 0):
        self.names = [s.name for s in specs]
        self._specs = list(specs)
        rng = random.Random(seed)
        self._pending = [fire_layout(s.center_xy, s.radius_m, s.flame_count, s.max_scale, rng) for s in specs]

    def new_flames(self, elapsed_s: float) -> List[List[Flame]]:
        """Per fire, the flames lit since the previous call."""
        pending, self._pending = self._pending, [[] for _ in self._specs]
        return pending

    def truth(self, elapsed_s: float) -> List[FireTruth]:
        truths = []
        for s in self._specs:
            angles = [2 * math.pi * i / 48 for i in range(48)]
            ring = [
                (s.center_xy[0] + s.radius_m * math.cos(a), s.center_xy[1] + s.radius_m * math.sin(a)) for a in angles
            ]
            truths.append(FireTruth(s.name, math.pi * s.radius_m ** 2, s.center_xy, [ring]))
        return truths


class SpreadingFires:
    """Fires that start small and spread downwind until they reach the edge of the world.

    Every ground cell gets the earliest time any fire can reach it, so fires
    that meet share the ground between them instead of overlapping.
    """

    def __init__(self, specs, wind: Wind, seed: int = 0):
        self.names = [s.name for s in specs]
        self.wind = wind
        # 20 % of the 10 m wind speed, for fully dry grass.
        self.head_speed_ms = 0.2 * wind.speed_10m_ms
        wind_kmh = 3.6 * wind.speed_10m_ms
        length_to_breadth = 1.0 + 0.0012 * min(wind_kmh, 50.0) ** 2.154
        self._eccentricity = math.sqrt(1.0 - 1.0 / length_to_breadth ** 2)

        self._rng = random.Random(seed)
        self._cells_per_side = int(2 * GRID_RANGE * TILE_SIZE_M / CELL_M)
        # Tiles are centred on multiples of the tile size.
        self._west = self._south = -(GRID_RANGE + 0.5) * TILE_SIZE_M
        self.arrival_s, self.owner = self._spread([s.center_xy for s in specs], self._ground_speed())
        self._shown_until_s = -math.inf

    def new_flames(self, elapsed_s: float) -> List[List[Flame]]:
        """Per fire, the flames lit since the previous call."""
        lit = (self.arrival_s > self._shown_until_s) & (self.arrival_s <= elapsed_s)
        self._shown_until_s = elapsed_s
        flames = [[] for _ in self.names]
        for row, col in zip(*np.nonzero(lit)):
            # A flame on every other cell already looks like a closed front.
            if (row + col) % 2 == 0:
                x, y = self._cell_center(row, col)
                flames[self.owner[row, col]].append(
                    Flame((x, y, 0.0), self._rng.uniform(0, 2 * math.pi), self._rng.uniform(2.0, 5.0))
                )
        return flames

    def truth(self, elapsed_s: float) -> List[FireTruth]:
        truths = []
        for index, name in enumerate(self.names):
            burned = (self.owner == index) & (self.arrival_s <= elapsed_s)
            rows, cols = np.nonzero(burned)
            center = self._cell_center(rows.mean(), cols.mean())
            truths.append(FireTruth(name, float(burned.sum()) * CELL_M ** 2, center, self._outlines(burned)))
        return truths

    def _cell_center(self, row: float, col: float) -> XY:
        return float(self._west + (col + 0.5) * CELL_M), float(self._south + (row + 0.5) * CELL_M)

    def _outlines(self, burned: np.ndarray) -> List[List[XY]]:
        # Contours run through cell centres; enlarging the mask puts them on the cell edges.
        k = 4
        mask = np.kron(burned.astype(np.uint8), np.ones((k, k), np.uint8))
        contours, _ = cv2.findContours(np.pad(mask, 1), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        return [
            [(float(self._west + (u - 0.5) * CELL_M / k), float(self._south + (v - 0.5) * CELL_M / k))
             for u, v in contour[:, 0]]
            for contour in contours if len(contour) >= 3
        ]

    def _ground_speed(self) -> np.ndarray:
        """Relative spread speed per cell: slower on green ground, and patchy everywhere."""
        is_dry = dry_ground(WORLD_SEED)
        speed = np.empty((self._cells_per_side, self._cells_per_side))
        patches = {}
        for row in range(self._cells_per_side):
            for col in range(self._cells_per_side):
                x, y = self._cell_center(row, col)
                tile = (row * CELL_M // TILE_SIZE_M, col * CELL_M // TILE_SIZE_M)
                patch = patches.setdefault(tile, self._rng.uniform(0.6, 1.4))
                speed[row, col] = patch * (1.0 if is_dry(x, y) else GREEN_GROUND_SPEED)
        return speed

    def _spread(self, centers: Sequence[XY], ground_speed: np.ndarray):
        """Earliest arrival time and owning fire per cell (shortest paths over the grid)."""
        n = self._cells_per_side
        steps = []
        for dr in range(-3, 4):
            for dc in range(-3, 4):
                if math.gcd(dr, dc) == 1:
                    off_wind = math.atan2(dr, dc) - self.wind.toward_rad
                    # Ellipse with the ignition point at its rear focus.
                    e = self._eccentricity
                    speed = self.head_speed_ms * (1.0 - e) / (1.0 - e * math.cos(off_wind))
                    steps.append((dr, dc, CELL_M * math.hypot(dr, dc) / speed))

        arrival = np.full((n, n), np.inf)
        owner = np.full((n, n), -1, dtype=np.int32)
        queue = []
        for index, center in enumerate(centers):
            for row in range(n):
                for col in range(n):
                    if math.dist(self._cell_center(row, col), center) <= IGNITION_RADIUS_M:
                        arrival[row, col], owner[row, col] = 0.0, index
                        queue.append((0.0, row, col))
        heapq.heapify(queue)
        while queue:
            time_s, row, col = heapq.heappop(queue)
            if time_s > arrival[row, col]:
                continue
            for dr, dc, seconds in steps:
                r, c = row + dr, col + dc
                if 0 <= r < n and 0 <= c < n:
                    reached = time_s + seconds * 2.0 / (ground_speed[row, col] + ground_speed[r, c])
                    if reached < arrival[r, c]:
                        arrival[r, c], owner[r, c] = reached, owner[row, col]
                        heapq.heappush(queue, (reached, r, c))
        return arrival, owner
