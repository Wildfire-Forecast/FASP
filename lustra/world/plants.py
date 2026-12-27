"""Where every tree, shrub and tuft of grass stands, from the measured canopy heights."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import numpy as np

from .layout import CLEARING_RADIUS_M, WORLD_SEED
from .models import PINE_HEIGHT_M, PINE_VARIANTS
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


def place_plants(terrain: Terrain, seed: int = WORLD_SEED) -> Dict[str, Instances]:
    rng = np.random.default_rng(seed)
    placed = {}

    x, y = _scattered(terrain, _TREE_SPACING_M, rng)
    canopy = terrain.canopy_at(x, y)
    # Taller pines stand further apart: about 400 a hectare at 6 m, 260 at 16 m.
    keep = ((terrain.cover_at(x, y) == FOREST) & (rng.random(len(x)) < np.clip(1.22 - 0.036 * canopy, 0.5, 1.0))
            & (np.hypot(x, y) > CLEARING_RADIUS_M))
    x, y, height = x[keep], y[keep], np.clip(canopy[keep] * rng.uniform(0.9, 1.25, keep.sum()), 3.0, 24.0)
    variant = rng.integers(0, PINE_VARIANTS, len(x))
    tall = height / PINE_HEIGHT_M
    wide = tall ** 0.75 * rng.uniform(0.85, 1.15, len(x))
    scales = np.column_stack([wide, wide, tall])
    for v in range(PINE_VARIANTS):
        mine = variant == v
        placed[f"SM_LustraPine{v}"] = _instances(terrain, x[mine], y[mine], scales[mine], rng)

    x, y = _scattered(terrain, 3.2, rng)
    share = np.choose(terrain.cover_at(x, y), list({BARE: 0.0, GRASS: 0.05, SHRUB: 0.55, FOREST: 0.14, BUILT: 0.0}.values()))
    keep = (rng.random(len(x)) < share) & (np.hypot(x, y) > CLEARING_RADIUS_M)
    size = rng.uniform(0.6, 1.5, keep.sum())[:, None] * [1.0, 1.0, 0.9]
    placed["SM_LustraShrub"] = _instances(terrain, x[keep], y[keep], size, rng)

    x, y = _scattered(terrain, 2.4, rng)
    share = np.choose(terrain.cover_at(x, y), list({BARE: 0.03, GRASS: 0.60, SHRUB: 0.25, FOREST: 0.03, BUILT: 0.0}.values()))
    keep = (rng.random(len(x)) < share) & (np.hypot(x, y) > CLEARING_RADIUS_M)
    size = rng.uniform(0.7, 1.6, keep.sum())[:, None] * [1.3, 1.3, 1.0]
    placed["SM_LustraGrass"] = _instances(terrain, x[keep], y[keep], size, rng)
    return placed
