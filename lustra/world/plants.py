"""Where every tree, shrub, tuft of grass and rock stands, from the measured canopy heights."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import numpy as np

from .layout import CLEARING_RADIUS_M, WORLD_SEED
from .models import GRASS_PATCH_M, SHRUBS, TALL_PINES, YOUNG_PINES, plant_height_m
from .terrain import BARE, BUILT, FOREST, GRASS, SHRUB, Terrain

_TREE_SPACING_M = 5.0


@dataclass
class Instances:
    """Copies of one model: position (east, north, up), turn (counter-clockwise, radians) and size."""

    positions: np.ndarray  # (n, 3)
    yaws_rad: np.ndarray
    scales: np.ndarray  # (n, 3): east, north, up in the model's own axes


def _scattered(terrain: Terrain, spacing_m: float, rng):
    """Points in a jittered grid, one per spacing x spacing square."""
    n = int(2 * terrain.half_size_m / spacing_m)
    col, row = np.meshgrid(np.arange(n), np.arange(n))
    x = (col.ravel() + rng.uniform(0.08, 0.92, n * n)) * spacing_m - terrain.half_size_m
    y = (row.ravel() + rng.uniform(0.08, 0.92, n * n)) * spacing_m - terrain.half_size_m
    return x, y


def _instances(terrain, x, y, scales, rng) -> Instances:
    return Instances(np.column_stack([x, y, terrain.height(x, y)]), rng.uniform(0, 2 * np.pi, len(x)), scales)


def _clear(terrain: Terrain, x, y, from_road_m: float, from_building_m: float):
    """Whether points are far enough from the drone's start, the roads and the houses."""
    clear = np.hypot(x, y) > CLEARING_RADIUS_M
    if terrain.settlement is not None:
        for paved in (False, True):
            clear &= ~terrain.settlement.on_road(x, y, paved, from_road_m)
        clear &= ~terrain.settlement.on_building(x, y, from_building_m)
    return clear


def place_plants(terrain: Terrain, seed: int = WORLD_SEED) -> Dict[str, Instances]:
    rng = np.random.default_rng(seed)
    placed = {}

    def place(kind, x, y, scales):
        placed[f"SM_Lustra{kind}"] = _instances(terrain, x, y, scales, rng)

    x, y = _scattered(terrain, _TREE_SPACING_M, rng)
    canopy = terrain.canopy_at(x, y)
    # Taller pines stand further apart: about 400 a hectare at 6 m, 260 at 16 m.
    keep = ((terrain.cover_at(x, y) == FOREST) & (rng.random(len(x)) < np.clip(1.22 - 0.036 * canopy, 0.5, 1.0))
            & _clear(terrain, x, y, 1.0, 4.0))
    x, y, height = x[keep], y[keep], np.clip(canopy[keep] * rng.uniform(0.9, 1.25, keep.sum()), 3.0, 24.0)
    # Each group of models covers the heights it looks right at.
    is_tall = height > rng.uniform(9.0, 12.0, len(x))
    choice = rng.integers(0, 3, len(x))
    for kinds, group in ((TALL_PINES, is_tall), (YOUNG_PINES, ~is_tall)):
        for i, kind in enumerate(kinds):
            mine = group & (choice == i)
            tall = height[mine] / plant_height_m(kind)
            wide = tall ** 0.75 * rng.uniform(0.9, 1.15, mine.sum())
            place(kind, x[mine], y[mine], np.column_stack([wide, wide, tall]))

    def scatter(kinds, spacing_m, share_of_cover, smallest, largest, from_road_m=0.5, from_building_m=1.5):
        x, y = _scattered(terrain, spacing_m, rng)
        share = np.choose(terrain.cover_at(x, y), [share_of_cover.get(c, 0.0) for c in range(5)])
        keep = (rng.random(len(x)) < share) & _clear(terrain, x, y, from_road_m, from_building_m)
        x, y, choice = x[keep], y[keep], rng.integers(0, len(kinds), keep.sum())
        for i, kind in enumerate(kinds):
            mine = choice == i
            place(kind, x[mine], y[mine], np.outer(rng.uniform(smallest, largest, mine.sum()), np.ones(3)))

    scatter(SHRUBS, 3.6, {GRASS: 0.05, SHRUB: 0.55, FOREST: 0.20}, 0.5, 1.1)
    scatter(("DryBush",), 3.4, {BARE: 0.04, GRASS: 0.10, SHRUB: 0.30, FOREST: 0.16}, 0.8, 1.7)
    scatter(("GrassTuft",), 2.4, {BARE: 0.04, SHRUB: 0.30, FOREST: 0.12}, 1.1, 2.4)
    # Open fields are covered in whole patches of dry grass.
    scatter(("GrassPatch",), GRASS_PATCH_M, {GRASS: 0.92, SHRUB: 0.12}, 0.85, 1.25, from_road_m=1.2, from_building_m=2.0)
    scatter(("Rock",), 14.0, {BARE: 0.12, GRASS: 0.10, SHRUB: 0.20, FOREST: 0.06}, 0.15, 0.6)
    scatter(("FallenTrunk",), 30.0, {FOREST: 0.12}, 0.7, 1.4)
    return placed
