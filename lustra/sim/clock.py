"""Reads Unreal's time from the depth image, so that the labels know what the flames looked like.

The flames' material plays its pictures by Unreal's own clock, which the plugin
doesn't report. The level therefore has a clock (see clock_material in
unreal_project/Scripts/build_level.py) that only shows in the depth image, in a
strip at the left edge that is cut off afterwards. It is a column of cells, each
nearer or further away: one that is always near, the 32 bits of the time as a
floating-point number (highest first), their parity, and one that is always far.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

CLOCK_CELLS = 35
CLOCK_NEAR_M, CLOCK_FAR_M = 0.4, 0.8


def read_clock(strip_m: np.ndarray) -> Optional[float]:
    """Unreal's time in seconds from the strip of the depth image, or None if there is no clock in it."""
    height, width = strip_m.shape
    rows = ((np.arange(CLOCK_CELLS) + 0.5) * height / CLOCK_CELLS).astype(int)
    depth = strip_m[rows, width // 2]
    near = np.abs(depth - CLOCK_NEAR_M) < 0.05
    if not (near | (np.abs(depth - CLOCK_FAR_M) < 0.05)).all():
        return None
    first, bits, parity, last = near[0], near[1:33], near[33], near[34]
    if not first or last or bits.sum() % 2 != parity:
        return None
    seconds = float(np.packbits(bits).view(">f4")[0])
    return seconds if np.isfinite(seconds) and seconds >= 0 else None
