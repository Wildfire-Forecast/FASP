"""Conversion between Lustra's world frame and the plugin's.

Lustra: x east, y north, z up, ground at z = 0, metres.
Plugin: x north, y east, z down, origin at the level's Player Start, metres.

This is the only place that knows about the difference. ``ground_down_m`` is
the plugin-frame z of the ground, i.e. how far the ground lies below the
Player Start.
"""

from __future__ import annotations

import math
from typing import Sequence, Tuple


def enu_to_ned(point: Sequence[float], ground_down_m: float = 0.0) -> Tuple[float, float, float]:
    east, north, up = (float(v) for v in point)
    return north, east, ground_down_m - up


def look_at_quaternion(eye: Sequence[float], target: Sequence[float]) -> Tuple[float, float, float, float]:
    """Level (roll-free) orientation, as (x, y, z, w), looking from eye to target.

    Both points are in the Lustra frame. Looking straight down faces north.
    """
    north, east, down = enu_to_ned([float(t) - float(e) for t, e in zip(target, eye)])
    horizontal = math.hypot(north, east)
    yaw = math.atan2(east, north) if horizontal > 1e-9 else 0.0
    pitch = math.atan2(-down, horizontal)
    cy, sy = math.cos(yaw / 2.0), math.sin(yaw / 2.0)
    cp, sp = math.cos(pitch / 2.0), math.sin(pitch / 2.0)
    return -sy * sp, cy * sp, sy * cp, cy * cp


def yaw_quaternion(yaw_rad: float) -> Tuple[float, float, float, float]:
    """(x, y, z, w) for a counter-clockwise (seen from above) turn in the Lustra frame."""
    return 0.0, 0.0, math.sin(-yaw_rad / 2.0), math.cos(-yaw_rad / 2.0)
