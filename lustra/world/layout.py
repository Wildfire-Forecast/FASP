"""Positions of ground tiles, vegetation and flames, independent of any engine.

Standard library only: Unreal's built-in Python runs this too. The same seed
always gives the same world.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Callable, List, Tuple

FLAME_ASSET = "SM_LustraFire"
# Half the width of the flame mesh at scale 1.
FLAME_HALF_WIDTH_M = 0.31
TILE_SIZE_M = 4.0
GRID_RANGE = 25  # tiles from the centre to the edge
# The level is baked with this seed, and spreading fires follow its dry patches.
WORLD_SEED = 0
# Kept free of vegetation: Lustra measures the ground height here.
CLEARING_RADIUS_M = 8.0


@dataclass(frozen=True)
class Placement:
    asset: str
    position: Tuple[float, float, float]
    yaw_rad: float
    scale: float = 1.0


@dataclass(frozen=True)
class Flame:
    position: Tuple[float, float, float]
    yaw_rad: float
    scale: float


def dry_ground(seed: int = WORLD_SEED) -> Callable[[float, float], bool]:
    """Function telling whether the ground tile at (x, y) is dry dirt rather than grass."""
    rng = random.Random(seed)
    phase_x, phase_y = rng.uniform(0, 1000), rng.uniform(0, 1000)

    def is_dry(x: float, y: float) -> bool:
        x, y = (TILE_SIZE_M * math.floor(v / TILE_SIZE_M + 0.5) for v in (x, y))
        coarse = math.sin((x + phase_x) / 40.0) + math.cos((y + phase_y) / 40.0)
        fine = (math.sin((x + phase_x) / 8.0) + math.cos((y + phase_y) / 12.0)) * 0.5
        return (coarse + fine) / 2.0 <= -0.2

    return is_dry


def biome_layout(seed: int = WORLD_SEED) -> List[Placement]:
    """Ground tiles in wet (grass) and dry (dirt) patches, with matching vegetation."""
    is_dry = dry_ground(seed)
    rng = random.Random(seed)
    placements = []
    for ix in range(-GRID_RANGE, GRID_RANGE):
        for iy in range(-GRID_RANGE, GRID_RANGE):
            x, y = ix * TILE_SIZE_M, iy * TILE_SIZE_M
            is_wet = not is_dry(x, y)
            quarter_turn = rng.randrange(4) * math.pi / 2.0
            placements.append(Placement("SM_LustraGrass" if is_wet else "SM_LustraDirt", (x, y, 0.0), quarter_turn))

            asset, scale = _pick_vegetation(rng, is_wet)
            yaw = rng.uniform(0, 2 * math.pi)
            if asset and math.hypot(x, y) > CLEARING_RADIUS_M:
                placements.append(Placement(asset, (x, y, 0.0), yaw, scale))
    return placements


def _pick_vegetation(rng: random.Random, is_wet: bool):
    roll = rng.random()
    if is_wet:
        if roll < 0.25:
            return rng.choice(["SM_LustraOak", "SM_LustraBush", "SM_LustraPine"]), 1.0
    elif roll < 0.05:
        return "SM_LustraDeadTree", 1.0
    elif roll < 0.15:
        if rng.random() < 0.5:
            return "SM_LustraDeadTree", 0.2
        return rng.choice(["SM_LustraSmallRock", "SM_LustraMediumRock", "SM_LustraBigRock"]), 1.0
    return None, 1.0


def fire_layout(center_xy: Tuple[float, float], radius_m: float, flame_count: int, max_scale: float,
                rng: random.Random) -> List[Flame]:
    """Flames filling a disc: the largest in the middle, none reaching past radius_m."""
    flames = []
    for i in range(flame_count):
        scale = max_scale if i == 0 else rng.uniform(1.0, max_scale)
        reach = max(0.0, radius_m - FLAME_HALF_WIDTH_M * math.sqrt(2.0) * scale)
        distance = 0.0 if i == 0 else reach * math.sqrt(rng.random())
        angle = rng.uniform(0, 2 * math.pi)
        x = center_xy[0] + distance * math.cos(angle)
        y = center_xy[1] + distance * math.sin(angle)
        flames.append(Flame((x, y, 0.0), rng.uniform(0, 2 * math.pi), scale))
    return flames
