"""Known ground-truth fire cluster placements from world setup.

Single source of truth for the fire clusters LustraApp.setup_simulation()
spawns -- kept here (instead of inline in app.py) so the accuracy
instrumentation and the spawn calls can't drift apart. If you change where
fires burn, edit this list.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple


@dataclass(frozen=True)
class FireSpawnSpec:
    name: str
    center_xy: Tuple[float, float]
    # All flames stay inside this circle (see lustra.world.layout.fire_layout).
    radius_m: float
    flame_count: int
    max_scale: float


FIRE_SPAWN_SPECS = [
    FireSpawnSpec("fire_1", (25.0, 25.0), radius_m=10.0, flame_count=49, max_scale=20.0),
    FireSpawnSpec("fire_2", (70.0, -10.0), radius_m=7.5, flame_count=64, max_scale=15.0),
    FireSpawnSpec("fire_3", (-50.0, -25.0), radius_m=12.5, flame_count=36, max_scale=25.0),
]
