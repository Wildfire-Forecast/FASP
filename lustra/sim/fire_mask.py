"""Which pixels show flames, worked out from where the flames stand.

The plugin's segmentation camera leaves out foliage and doesn't see the holes
in a flame picture, so it can't tell whether a fire is hidden behind trees.
Here every flame picture is projected into the image and compared with Unreal's
depth image, which has the trees and the ground in it but not the flames.
Smoke is ignored: a fire behind thick smoke still counts as visible.
"""

from __future__ import annotations

import math
import os
from functools import lru_cache
from typing import Iterable

import cv2
import numpy as np

from ..vision.geometry import get_camera_basis
from ..world.fires import FlameBlock
from ..world.layout import FLAME_BLOCK_M, FLAME_COLUMNS, FLAME_FRAMES, FLAME_VARIANTS
from ..world.models import TEXTURE_DIR, flame_cards, flame_model, flame_model_height_m

# A pixel counts as flame where the picture is, on average over its loop, at least this opaque.
MIN_MEAN_OPACITY = 0.3
_NEAR_M = 0.5


@lru_cache(maxsize=1)
def flame_silhouettes() -> np.ndarray:
    """Mean opacity (0 to 1) of each looping flame, as (variant, mirrored, row, column) with the top row first."""
    sheet = cv2.imread(os.path.join(TEXTURE_DIR, "flame.png"), cv2.IMREAD_UNCHANGED)
    if sheet is None:
        raise FileNotFoundError(f"Missing {TEXTURE_DIR}/flame.png")
    rows = FLAME_FRAMES // FLAME_COLUMNS  # that one loop takes up
    height, width = sheet.shape[0] // (rows * FLAME_VARIANTS), sheet.shape[1] // FLAME_COLUMNS
    frames = sheet[..., 3].reshape(FLAME_VARIANTS, rows, height, FLAME_COLUMNS, width)
    mean = (frames.mean(axis=(1, 3)) / 255.0).astype(np.float32)
    mean = np.stack([cv2.resize(m, (32, 64), interpolation=cv2.INTER_AREA) for m in mean])
    return np.ascontiguousarray(np.stack([mean, mean[:, :, ::-1]], axis=1))


def fire_ids(blocks: Iterable[FlameBlock], depth_m: np.ndarray, eye, target, up, focal_px: float) -> np.ndarray:
    """Index of the nearest visible fire per pixel, -1 where there is none."""
    height, width = depth_m.shape
    eye = np.asarray(eye, dtype=np.float64)
    forward, right, true_up = get_camera_basis(eye, np.asarray(target, dtype=np.float64), np.asarray(up, dtype=np.float64))
    ids = np.full(depth_m.shape, -1, np.int32)
    nearest = depth_m.astype(np.float32).copy()
    silhouettes = flame_silhouettes()
    rows, cols = silhouettes.shape[2:]
    picture_corners = np.float32([[0, rows], [cols, rows], [cols, 0], [0, 0]])
    slopes = np.array([width / 2, height / 2]) / focal_px

    for block in blocks:
        base = np.array(block.position)
        to_camera = eye - base
        length = math.hypot(to_camera[0], to_camera[1])
        if length < 1e-6:
            continue
        middle = to_camera - [0.0, 0.0, block.height_m]
        reach = FLAME_BLOCK_M + 1.5 * block.height_m
        ahead, aside, above = -middle @ forward, abs(middle @ right), abs(middle @ true_up)
        if ahead < -reach or aside > slopes[0] * max(ahead, 0) + 1.5 * reach or above > slopes[1] * max(ahead, 0) + 1.5 * reach:
            continue  # not in the picture
        # Every picture in a block turns the same way, to face the camera.
        toward = np.array([to_camera[0] / length, to_camera[1] / length, 0.0])
        sideways = np.array([toward[1], -toward[0], 0.0])  # the way the material in build_level.py turns them
        cos, sin = math.cos(block.yaw_rad), math.sin(block.yaw_rad)
        model_height_m = flame_model_height_m(flame_model(block.height_m))
        stretch = block.height_m / model_height_m
        for card in flame_cards(model_height_m):
            foot = base + [card.x * cos - card.y * sin, card.x * sin + card.y * cos, card.bottom * stretch]
            half, tip = sideways * card.width / 2, np.array([0.0, 0.0, card.height * stretch])
            corners = np.array([foot - half, foot + half, foot + half + tip, foot - half + tip]) - eye
            z = corners @ forward
            if z.min() < _NEAR_M:
                continue
            u = width / 2 + focal_px * (corners @ right) / z
            v = height / 2 - focal_px * (corners @ true_up) / z
            left, top = max(0, int(u.min())), max(0, int(v.min()))
            end_u, end_v = min(width, int(u.max()) + 1), min(height, int(v.max()) + 1)
            if left >= end_u or top >= end_v:
                continue
            in_window = np.float32(np.column_stack([u - left, v - top]))
            window = (end_u - left, end_v - top)
            warp = cv2.getPerspectiveTransform(picture_corners, in_window)
            opacity = cv2.warpPerspective(silhouettes[card.variant, int(card.mirrored)], warp, window, flags=cv2.INTER_LINEAR)
            # Depth of the picture's plane along each pixel's ray.
            us = (np.arange(left, end_u) + 0.5 - width / 2) / focal_px
            vs = (np.arange(top, end_v) + 0.5 - height / 2) / focal_px
            facing = us[None] * (right @ toward) - vs[:, None] * (true_up @ toward) + forward @ toward
            with np.errstate(divide="ignore"):
                plane_depth = (corners[0] @ toward) / facing
            part = np.s_[top:end_v, left:end_u]
            shown = (opacity >= MIN_MEAN_OPACITY) & (plane_depth > 0) & (plane_depth < nearest[part])
            ids[part][shown] = block.fire_index
            nearest[part][shown] = plane_depth[shown]
    return ids
