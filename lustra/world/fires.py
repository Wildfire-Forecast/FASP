"""The simulated fires: what burns when, and each fire's true outline.

Spreading fires deliberately share nothing with lustra.prediction. Scoring a
forecast against its own spread model would only show that the model agrees
with itself. Here the head speed comes from rules of thumb fitted to observed
wildfires, and patchy ground makes the outline irregular.

References
----------
Cruz, M. G. and Alexander, M. E. (2019). The 10% wind speed rule of thumb for
    estimating a wildfire's forward rate of spread in forests and shrublands.
    Annals of Forest Science 76, 44. Best above 30 km/h of wind and in dry
    fuel, so it is a stretch at the default wind.
Cruz, M. G., Alexander, M. E. and Kilinc, M. (2022). Wildfire Rates of Spread in
    Grasslands under Critical Burning Conditions. Fire 5(2), 55. The same for
    grass, with 20 %.
Alexander, M. E. (1985). Estimating the length-to-breadth ratio of elliptical
    forest fire patterns.
McArthur, A. G. (1967). Fire behaviour in eucalypt forests. Uphill, the speed
    doubles for every 10 degrees.
Sullivan, A. L. et al. (2014). A downslope fire spread correction factor based
    on landscape-scale fire behaviour. Environmental Modelling & Software 62,
    153-163. Downhill, it levels off at about half the speed on flat ground.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Dict, Hashable, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra

from .layout import FLAME_BLOCK_M, SCORCH_BLOCK_M, SMOKE_BLOCK_M
from .terrain import BARE, BUILT, FOREST, GRASS, SHRUB, Terrain

XY = Tuple[float, float]

IGNITION_RADIUS_M = 6.0
# Fires are worked out this far ahead when they are lit.
MAX_SPREAD_S = 3 * 3600.0
# Low fires burn as a line that moves in steps of this many seconds.
LINE_STEP_S = 4.0
# The ground behind that line is blackened this far in, less often. Whole blocks are black further in.
SCORCH_STEP_S = 8.0
SCORCH_DEPTHS_M = (6.0, 12.0, 18.0, 24.0)
MAX_SLOPE_DEG = 20.0  # the uphill rule isn't tested on steeper ground

# Share of the 10 m wind speed the head reaches.
_WIND_SHARE = {FOREST: 0.10, SHRUB: 0.10, GRASS: 0.20, BARE: 0.01, BUILT: 0.0}
# How long flames stand in one place, seconds. Rounded guesses, not fitted to data.
_FLAMING_S = {FOREST: 90.0, SHRUB: 50.0, GRASS: 20.0, BARE: 10.0, BUILT: 0.0}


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


@dataclass(frozen=True)
class FlameBlock:
    """Flames filling one square of ground."""

    fire_index: int
    position: Tuple[float, float, float]
    yaw_rad: float
    height_m: float
    # A piece of a burning line this long instead, along the model's x axis, with the burnt side towards its -y.
    line_m: Optional[float] = None


@dataclass(frozen=True)
class ScorchBlock:
    """Burnt ground: a square block, or a piece behind a burning line."""

    position: Tuple[float, float, float]
    yaw_rad: float = 0.0
    # Along its x axis (east before it is turned), and across. Blocks overlap a little, or their faded edges would show as a grid.
    size_m: Tuple[float, float] = (1.1 * SCORCH_BLOCK_M, 1.1 * SCORCH_BLOCK_M)


@dataclass(frozen=True)
class BurningScene:
    """Everything of the fires that should be standing in the level at one moment."""

    flames: Dict[Hashable, FlameBlock]  # blocks by (row, column), pieces of a line by (row, column, "line")
    smoke: Dict[Tuple[int, int], Tuple[float, float, float]]
    scorched: Dict[Hashable, ScorchBlock]  # like the flames


def slope_factor(slope_deg):
    """Speed relative to flat ground, for a slope in the direction of spread (negative is downhill)."""
    s = np.clip(slope_deg, -MAX_SLOPE_DEG, MAX_SLOPE_DEG)
    doubling = np.exp2(np.abs(s) / 10.0)
    return np.where(s >= 0, doubling, doubling / (2.0 * doubling - 1.0))


class Fires:
    """Fires described by when they reach each cell of the terrain and how long it then burns."""

    def __init__(self, names: Sequence[str], terrain: Terrain, arrival_s: np.ndarray, owner: np.ndarray,
                 flaming_s: np.ndarray, wind: Wind, seed: int):
        self.names = list(names)
        self.terrain = terrain
        self.wind = wind
        self.cell_m = terrain.cell_m
        self.arrival_s, self.owner = arrival_s, owner
        self._cells = arrival_s.shape[0]
        self._ends_s = arrival_s + flaming_s
        self._seed = seed

        cover = terrain.cover[:-1, :-1]
        canopy = terrain.canopy_at(*self._centers())
        rng = np.random.default_rng(seed)
        height = np.select([cover == FOREST, cover == SHRUB], [1.4 * canopy, 4.0], 2.0)
        height[cover == BARE] = 0.8
        self._flame_height_m = height * rng.uniform(0.8, 1.2, height.shape)

        # Grass burns out within seconds, so its flames stand in a thin line. Elsewhere they fill the blocks.
        self._in_line = np.isin(cover, (GRASS, BARE)) & np.isfinite(flaming_s)
        self._flame_start, self._flame_end = self._blocks(FLAME_BLOCK_M, ~self._in_line)
        k = self._per_block(FLAME_BLOCK_M)
        self._block_arrival = self._grouped(arrival_s, k).mean(axis=(1, 3))
        self._smoke_start, self._smoke_end = self._blocks(SMOKE_BLOCK_M, np.isfinite(arrival_s))
        groups = self._grouped(arrival_s, self._per_block(SCORCH_BLOCK_M))
        burns = np.isfinite(groups)
        # Fire goes around houses, and the ground beside them is burnt all the same.
        self._scorch_at = np.where(burns.mean(axis=(1, 3)) >= 0.5, np.where(burns, groups, -np.inf).max(axis=(1, 3)), np.inf)

    @classmethod
    def static(cls, specs, terrain: Terrain, wind: Wind, seed: int = 0) -> "Fires":
        """Fires that never change, as in the original PyBullet scene."""
        cells = terrain.cover.shape[0] - 1
        arrival, owner = np.full((cells, cells), np.inf), np.full((cells, cells), -1, np.int32)
        for index, spec in enumerate(specs):
            inside = _within(terrain, spec.center_xy, spec.radius_m)
            arrival[inside], owner[inside] = 0.0, index
        return cls([s.name for s in specs], terrain, arrival, owner, np.full_like(arrival, np.inf), wind, seed)

    @classmethod
    def spreading(cls, specs, terrain: Terrain, wind: Wind, seed: int = 0) -> "Fires":
        """Fires that start small and spread with the wind and uphill.

        Every cell gets the earliest time any fire can reach it, so fires that
        meet share the ground between them instead of overlapping.
        """
        arrival, owner = _spread([s.center_xy for s in specs], terrain, wind, seed)
        cell_cover = terrain.cover[:-1, :-1]
        flaming = np.vectorize(_FLAMING_S.get, otypes=[float])(np.arange(5))[cell_cover]
        return cls([s.name for s in specs], terrain, arrival, owner, flaming, wind, seed)

    def scene(self, elapsed_s: float, near_xy: XY, flame_range_m: float, smoke_range_m: float) -> BurningScene:
        """What burns, smokes and is burnt around a point."""
        flames = {}
        k = self._per_block(FLAME_BLOCK_M)
        for r, c in self._active(self._flame_start, self._flame_end, elapsed_s, near_xy, FLAME_BLOCK_M, flame_range_m):
            cells = np.s_[r * k:(r + 1) * k, c * k:(c + 1) * k]
            first = np.unravel_index(np.argmin(self.arrival_s[cells]), (k, k))
            flames[r, c] = FlameBlock(
                int(self.owner[cells][first]), self._ground_point(r, c, FLAME_BLOCK_M),
                random.Random(f"{self._seed}/{r}/{c}").uniform(0, 2 * math.pi),
                float(np.max(self._flame_height_m[cells])),
            )
        flames.update(self._lines(LINE_STEP_S * math.floor(elapsed_s / LINE_STEP_S), near_xy, flame_range_m))
        smoke = {
            (r, c): self._ground_point(r, c, SMOKE_BLOCK_M)
            for r, c in self._active(self._smoke_start, self._smoke_end, elapsed_s, near_xy, SMOKE_BLOCK_M, smoke_range_m)
        }
        scorched = {
            (r, c): ScorchBlock(self._ground_point(r, c, SCORCH_BLOCK_M))
            for r, c in self._active(self._scorch_at, np.full_like(self._scorch_at, np.inf), elapsed_s, near_xy,
                                     SCORCH_BLOCK_M, flame_range_m)
        }
        at_s = SCORCH_STEP_S * math.floor(elapsed_s / SCORCH_STEP_S)
        scorched.update({key: self._behind(line, at_s) for key, line in self._lines(at_s, near_xy, flame_range_m).items()})
        return BurningScene(flames, smoke, scorched)

    def _behind(self, line: FlameBlock, at_s: float) -> ScorchBlock:
        """The burnt ground between a piece of a burning line and the blocks that are all black."""
        x, y, _ = line.position
        inwards = math.sin(line.yaw_rad), -math.cos(line.yaw_rad)
        depth = SCORCH_DEPTHS_M[0]
        for further in SCORCH_DEPTHS_M[1:]:  # stop at the other side of a small fire
            row, col = (int((v + further * d + self.terrain.half_size_m) // self.cell_m) for v, d in ((y, inwards[1]), (x, inwards[0])))
            if not (0 <= row < self._cells and 0 <= col < self._cells) or at_s < self.arrival_s[row, col] < math.inf:
                break
            depth = further
        x, y = x + inwards[0] * (depth / 2 + 0.5), y + inwards[1] * (depth / 2 + 0.5)
        return ScorchBlock((x, y, self.terrain.height(x, y)), line.yaw_rad, (line.line_m + 1.5, depth))

    def _lines(self, at_s: float, near_xy: XY, range_m: float) -> Dict[Tuple[int, int, str], FlameBlock]:
        """Where the edge of the fire runs through grass, cut into pieces that join up.

        The edge is the contour of the arrival times. Between four neighbouring blocks' middles
        it is a straight piece, whose ends lie on the lines between the middles.
        """
        a = self._block_arrival
        corners = np.stack([a[:-1, :-1], a[:-1, 1:], a[1:, 1:], a[1:, :-1]])  # around the square
        crossed = np.isfinite(corners).all(axis=0) & (corners.min(axis=0) <= at_s) & (at_s < corners.max(axis=0))
        k = self._per_block(FLAME_BLOCK_M)
        pieces = {}
        for r, c in zip(*(i.tolist() for i in np.nonzero(crossed))):
            times = corners[:, r, c]
            x0, y0 = ((i + 0.5) * FLAME_BLOCK_M - self.terrain.half_size_m for i in (c, r))
            square = np.array([[0, 0], [1, 0], [1, 1], [0, 1.0]]) * FLAME_BLOCK_M + [x0, y0]
            if math.dist(square[0], near_xy) > range_m:
                continue
            ends = []
            for i in range(4):
                j = (i + 1) % 4
                if (times[i] <= at_s) != (times[j] <= at_s):
                    share = (at_s - times[i]) / (times[j] - times[i])
                    ends.append(square[i] + share * (square[j] - square[i]))
            burnt = square[times <= at_s].mean(axis=0) - square[times > at_s].mean(axis=0)
            for n in range(0, len(ends), 2):  # two pieces where the fire crosses a square twice
                start, end = ends[n:n + 2]
                middle, along = (start + end) / 2, end - start
                cell = tuple(np.clip(((middle[::-1] + self.terrain.half_size_m) / self.cell_m).astype(int), 0, self._cells - 1))
                length = float(np.hypot(*along))
                if length < 0.5 or not self._in_line[cell]:
                    continue
                if along[0] * burnt[1] - along[1] * burnt[0] > 0:  # keep the burnt side on the right
                    along = -along
                block = self.owner[r * k:(r + 2) * k, c * k:(c + 2) * k]
                pieces[(r, c, "line") if n == 0 else (r, c, "line2")] = FlameBlock(
                    int(block.max()), (float(middle[0]), float(middle[1]), self.terrain.height(*middle)),
                    math.atan2(along[1], along[0]), float(self._flame_height_m[cell]), length)
        return pieces

    def truth(self, elapsed_s: float) -> List[FireTruth]:
        truths = []
        for index, name in enumerate(self.names):
            burned = (self.owner == index) & (self.arrival_s <= elapsed_s)
            rows, cols = np.nonzero(burned)
            center = (float(self._at(cols.mean() + 0.5)), float(self._at(rows.mean() + 0.5)))
            truths.append(FireTruth(name, float(burned.sum()) * self.cell_m ** 2, center,
                                    self._outlines(burned, rows, cols)))
        return truths

    def _at(self, cells):
        """Coordinate of a (fractional) cell index."""
        return cells * self.cell_m - self.terrain.half_size_m

    def _centers(self):
        middle = self._at(np.arange(self._cells) + 0.5)
        return np.meshgrid(middle, middle)

    def _per_block(self, block_m: float) -> int:
        k = int(round(block_m / self.cell_m))
        if k * self.cell_m != block_m or self._cells % k:
            raise ValueError(f"The terrain can't be divided into blocks of {block_m} m")
        return k

    @staticmethod
    def _grouped(grid: np.ndarray, k: int) -> np.ndarray:
        n = grid.shape[0] // k
        return grid.reshape(n, k, n, k)

    def _blocks(self, block_m: float, included: np.ndarray):
        """When each block's first included cell lights and its last one goes out."""
        k = self._per_block(block_m)
        ends = np.where(np.isfinite(self.arrival_s) & included, self._ends_s, -np.inf)
        return self._grouped(np.where(included, self.arrival_s, np.inf), k).min(axis=(1, 3)), self._grouped(ends, k).max(axis=(1, 3))

    def _active(self, start, end, elapsed_s, near_xy, block_m, range_m):
        rows, cols = np.nonzero((start <= elapsed_s) & (elapsed_s < end))
        x, y = ((i + 0.5) * block_m - self.terrain.half_size_m for i in (cols, rows))
        near = np.hypot(x - near_xy[0], y - near_xy[1]) <= range_m
        return list(zip(rows[near].tolist(), cols[near].tolist()))

    def _ground_point(self, row: int, col: int, block_m: float) -> Tuple[float, float, float]:
        x, y = ((i + 0.5) * block_m - self.terrain.half_size_m for i in (col, row))
        return x, y, self.terrain.height(x, y)

    def _outlines(self, burned: np.ndarray, rows: np.ndarray, cols: np.ndarray) -> List[List[XY]]:
        # Contours run through cell centres; enlarging the mask puts them on the cell edges.
        k = 4
        top, left = rows.min(), cols.min()
        part = burned[top:rows.max() + 1, left:cols.max() + 1]
        mask = np.kron(part.astype(np.uint8), np.ones((k, k), np.uint8))
        contours, _ = cv2.findContours(np.pad(mask, 1), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        return [
            [(float(self._at(left + (u - 0.5) / k)), float(self._at(top + (v - 0.5) / k))) for u, v in contour[:, 0]]
            for contour in contours if len(contour) >= 3
        ]


def _within(terrain: Terrain, center: XY, radius_m: float) -> np.ndarray:
    middle = (np.arange(terrain.cover.shape[0] - 1) + 0.5) * terrain.cell_m - terrain.half_size_m
    return np.hypot(middle[None] - center[0], middle[:, None] - center[1]) <= radius_m


def _spread(centers: Sequence[XY], terrain: Terrain, wind: Wind, seed: int):
    """Earliest arrival time and owning fire per cell (shortest paths over the grid)."""
    cell = terrain.cell_m
    n = terrain.cover.shape[0] - 1
    rng = np.random.default_rng(seed)
    patch = cv2.resize(rng.uniform(0.6, 1.4, (n // 8 + 1, n // 8 + 1)), (n, n), interpolation=cv2.INTER_LINEAR)
    share = np.vectorize(_WIND_SHARE.get, otypes=[float])(np.arange(5))[terrain.cover[:-1, :-1]]
    head_ms = share * wind.speed_10m_ms * patch
    h = terrain.heights_m
    height = (h[:-1, :-1] + h[1:, :-1] + h[:-1, 1:] + h[1:, 1:]) / 4.0

    # Alexander (1985): the stronger the wind, the narrower the ellipse.
    length_to_breadth = 1.0 + 0.0012 * min(3.6 * wind.speed_10m_ms, 50.0) ** 2.154
    e = math.sqrt(1.0 - 1.0 / length_to_breadth ** 2)

    index = np.arange(n * n, dtype=np.int32).reshape(n, n)
    sources, targets, seconds = [], [], []
    for dr in range(-2, 3):
        for dc in range(-2, 3):
            if math.gcd(dr, dc) != 1:
                continue
            here = np.s_[max(0, -dr):n - max(0, dr), max(0, -dc):n - max(0, dc)]
            there = np.s_[max(0, dr):n + min(0, dr), max(0, dc):n + min(0, dc)]
            distance = cell * math.hypot(dr, dc)
            slope_deg = np.degrees(np.arctan((height[there] - height[here]) / distance))
            # Ellipse with the ignition point at its rear focus.
            off_wind = math.atan2(dr, dc) - wind.toward_rad
            shape = (1.0 - e) / (1.0 - e * math.cos(off_wind))
            speed = (head_ms[here] + head_ms[there]) / 2.0 * shape * slope_factor(slope_deg)
            speed = np.where((head_ms[here] > 0) & (head_ms[there] > 0), speed, 0.0)
            ok = speed > 1e-4
            sources.append(index[here][ok])
            targets.append(index[there][ok])
            seconds.append((distance / speed[ok]).astype(np.float32))
    graph = coo_matrix((np.concatenate(seconds), (np.concatenate(sources), np.concatenate(targets))),
                       shape=(n * n, n * n)).tocsr()

    fire_of = {}
    for fire, center in enumerate(centers):
        for i in index[_within(terrain, center, IGNITION_RADIUS_M)]:
            fire_of.setdefault(int(i), fire)
    starts = list(fire_of)
    arrival, _, origin = dijkstra(graph, indices=starts, min_only=True, return_predecessors=True, limit=MAX_SPREAD_S)
    owner = np.full(n * n, -1, np.int32)
    reached = np.isfinite(arrival)
    lookup = np.full(n * n, -1, np.int32)
    lookup[starts] = [fire_of[i] for i in starts]
    owner[reached] = lookup[origin[reached]]
    return arrival.reshape(n, n), owner.reshape(n, n)
