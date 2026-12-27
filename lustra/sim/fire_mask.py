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
from ..world.models import TEXTURE_DIR, flame_cards

# A pixel counts as flame where the picture is, on average over its loop, at least this opaque.
MIN_MEAN_OPACITY = 0.35
_NEAR_M = 0.5


@lru_cache(maxsize=1)
def flame_silhouette() -> np.ndarray:
    """Mean opacity (0 to 1) of the looping flame picture, top row first."""
    sheet = cv2.imread(os.path.join(TEXTURE_DIR, "flame.png"), cv2.IMREAD_UNCHANGED)
    if sheet is None:
        raise FileNotFoundError(f"Missing {TEXTURE_DIR}/flame.png")
    n = sheet.shape[0] // 8
    frames = sheet[..., 3].reshape(8, n, 8, n)
    return cv2.resize((frames.mean(axis=(0, 2)) / 255.0).astype(np.float32), (64, 64), interpolation=cv2.INTER_AREA)


def fire_ids(blocks: Iterable[FlameBlock], depth_m: np.ndarray, eye, target, up, focal_px: float) -> np.ndarray:
    """Index of the nearest visible fire per pixel, -1 where there is none."""
    height, width = depth_m.shape
    eye = np.asarray(eye, dtype=np.float64)
    forward, right, true_up = get_camera_basis(eye, np.asarray(target, dtype=np.float64), np.asarray(up, dtype=np.float64))
    ids = np.full(depth_m.shape, -1, np.int32)
    nearest = depth_m.astype(np.float32).copy()
    silhouette = flame_silhouette()
    n = silhouette.shape[0]
    picture_corners = np.float32([[0, n], [n, n], [n, 0], [0, 0]])

    for block in blocks:
        base = np.array(block.position)
        to_camera = eye - base
        length = math.hypot(to_camera[0], to_camera[1])
        if length < 1e-6:
            continue
        # Every picture in a block turns the same way, to face the camera.
        toward = np.array([to_camera[0] / length, to_camera[1] / length, 0.0])
        sideways = np.array([toward[1], -toward[0], 0.0])  # the way the material in build_level.py turns them
        cos, sin = math.cos(block.yaw_rad), math.sin(block.yaw_rad)
        for card in flame_cards(block.is_tall):
            foot = base + [card.x * cos - card.y * sin, card.x * sin + card.y * cos, card.bottom * block.height_m]
            half, tip = sideways * card.width / 2, np.array([0.0, 0.0, card.height * block.height_m])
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
            opacity = cv2.warpPerspective(silhouette, warp, window, flags=cv2.INTER_LINEAR)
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
