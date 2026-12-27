"""How much the smoke covers each pixel, worked out from where its puffs are.

Follows smoke_material in unreal_project/Scripts/build_level.py: puffs rise,
drift downwind, grow and fade, always facing the camera. Smoke is soft, so half
the image's resolution is enough.
"""

from __future__ import annotations

import math
import os
from functools import lru_cache
from typing import Iterable, Tuple

import cv2
import numpy as np

from ..vision.geometry import get_camera_basis
from ..world.layout import SMOKE_LIFE_S
from ..world.models import TEXTURE_DIR, smoke_puffs

_PICTURE_PX = 64
_STEP = 2


@lru_cache(maxsize=1)
def _pictures() -> np.ndarray:
    """Opacity of the 16 puffs with a clear edge, bottom row first."""
    sheet = cv2.imread(os.path.join(TEXTURE_DIR, "smoke.png"), cv2.IMREAD_UNCHANGED)[..., 3]
    n = sheet.shape[0] // 4
    cells = [sheet[r * n:(r + 1) * n, c * n:(c + 1) * n] for r in range(4) for c in range(4)]
    small = [cv2.resize(c, (_PICTURE_PX, _PICTURE_PX), interpolation=cv2.INTER_AREA)[::-1] for c in cells]
    return np.stack(small).astype(np.float32) / 255.0


def _smoothstep(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def puffs_at(bases: np.ndarray, time_s: float, toward_rad: float, lean: float):
    """Middle, width, opacity and picture of every puff at Unreal's time time_s."""
    centers, phases, pictures = smoke_puffs()
    age = np.modf(np.float32(time_s) / np.float32(SMOKE_LIFE_S) + phases.astype(np.float32))[0].astype(float)
    downwind = np.array([math.cos(toward_rad), math.sin(toward_rad), 0.0])
    across = np.array([-downwind[1], downwind[0], 0.0])
    offsets = (np.outer(centers[:, 0] * lean + 60 * lean * age ** 1.3, downwind) + np.outer(centers[:, 1], across)
               + np.outer(6 + 55 * age, [0, 0, 1.0]))
    n = len(bases)
    opacity = 0.45 * _smoothstep(0, 0.12, age) * (1 - _smoothstep(0.55, 1, age))
    return ((bases[:, None] + offsets[None]).reshape(-1, 3), np.tile(9 + 30 * age, n), np.tile(opacity, n),
            np.tile(pictures, n))


def visible_smoke(bases: Iterable, depth_m: np.ndarray, flame_depth_m: np.ndarray, eye, target, up, focal_px: float,
                  time_s: float, toward_rad: float, lean: float = 1.0) -> Tuple[np.ndarray, np.ndarray]:
    """Opacity (0 to 1) of all the smoke per pixel, and of the smoke in front of the flames."""
    full = depth_m.shape
    bases = np.array(list(bases), dtype=float).reshape(-1, 3)
    if not len(bases):
        return np.zeros(full, np.float32), np.zeros(full, np.float32)
    behind = depth_m[::_STEP, ::_STEP]
    fire = np.minimum(flame_depth_m[::_STEP, ::_STEP], behind)
    height, width = behind.shape
    f = focal_px / _STEP
    axes = np.stack(get_camera_basis(np.asarray(eye, float), np.asarray(target, float), np.asarray(up, float)))
    clear, clear_before_fire = np.ones(behind.shape, np.float32), np.ones(behind.shape, np.float32)
    us = ((np.arange(width) * _STEP + 0.5) / _STEP - width / 2) / f
    vs = ((np.arange(height) * _STEP + 0.5) / _STEP - height / 2) / f

    middles, sizes, opacities, pictures = puffs_at(bases, time_s, toward_rad, lean)
    from_eye = middles - np.asarray(eye, float)
    ahead, aside, above = (axes @ from_eye.T)
    reach = sizes * 0.75
    for i in np.nonzero((opacities > 0.005) & (ahead > -reach))[0]:
        near = ahead[i] - reach[i]
        if near > 1.0:
            spans = [(np.array([c - reach[i], c + reach[i]])[:, None] / np.array([near, ahead[i] + reach[i]])) for c in (aside[i], -above[i])]
            left, right = np.searchsorted(us, [spans[0].min(), spans[0].max()])
            top, bottom = np.searchsorted(vs, [spans[1].min(), spans[1].max()])
            if left >= right or top >= bottom:
                continue
        else:
            left, right, top, bottom = 0, width, 0, height
        distance = np.linalg.norm(from_eye[i])
        toward = -from_eye[i] / distance
        sideways = np.array([toward[1], -toward[0], 0.0])
        sideways /= max(np.linalg.norm(sideways), 1e-6)
        upward = np.cross(sideways, toward)
        upward *= np.sign(upward[2]) or 1.0
        # Rays are right * u - up * v + forward, so the distance along them is the depth.
        in_view = [axes @ a for a in (toward, sideways, upward)]
        u, v = us[left:right].astype(np.float32), vs[top:bottom].astype(np.float32)[:, None]
        along = [(a[1] * u - a[2] * v + a[0]).astype(np.float32) for a in in_view]
        with np.errstate(divide="ignore", invalid="ignore"):
            depth = np.where(along[0] < -1e-4, -distance / along[0], np.inf)
            x = (depth * along[1] / sizes[i] + 0.5) * _PICTURE_PX - 0.5
            y = (depth * along[2] / sizes[i] + 0.5) * _PICTURE_PX - 0.5
        x, y = (np.nan_to_num(a, nan=-9, posinf=-9, neginf=-9).astype(np.float32) for a in (x, y))
        shown = cv2.remap(_pictures()[pictures[i]], x, y, cv2.INTER_LINEAR) * np.float32(opacities[i])
        part = np.s_[top:bottom, left:right]
        clear[part] *= 1 - np.where(depth < behind[part], shown, 0)
        clear_before_fire[part] *= 1 - np.where(depth < fire[part], shown, 0)
    return tuple(cv2.resize(1 - a, full[::-1], interpolation=cv2.INTER_LINEAR) for a in (clear, clear_before_fire))
