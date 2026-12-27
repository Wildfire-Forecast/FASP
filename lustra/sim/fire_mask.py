"""Which pixels show flames, worked out from where the flames stand.

The plugin's segmentation camera leaves out foliage and doesn't see the holes
in a flame picture, so it can't tell whether a fire is hidden behind trees.
Here every flame picture is projected into the image and compared with Unreal's
depth image, which has the trees and the ground in it but not the flames. The
flames are drawn as they were at the moment of the image, which comes from the
clock in the depth image (see lustra.sim.clock).
Smoke is ignored: a fire behind thick smoke still counts as visible.
"""

from __future__ import annotations

import math
import os
from functools import lru_cache
from typing import Iterable, List, Optional, Tuple

import cv2
import numpy as np

from ..vision.geometry import get_camera_basis
from ..world.fires import FlameBlock
from ..world.layout import FLAME_BLOCK_M, FLAME_COLUMNS, FLAME_FRAMES, FLAME_VARIANTS
from ..world.models import TEXTURE_DIR, FlameCard, flame_cards, flame_frames_per_s, flame_model, flame_model_height_m

# A pixel counts as flame where the flames in front of the trees and the ground are together this opaque.
# Flames glow, so even thin ones look like fire.
MIN_OPACITY = 0.15
_NEAR_M = 0.5
_HALF_ON = np.array([[1, 0, 0.5], [0, 1, 0.5], [0, 0, 1]])
_HALF_BACK = np.array([[1, 0, -0.5], [0, 1, -0.5], [0, 0, 1]])


@lru_cache(maxsize=1)
def flame_pictures() -> List[np.ndarray]:
    """Opacity of every picture in flame.png as (variant, frame, row, column), top row first, at 1/1 to 1/8 size."""
    sheet = cv2.imread(os.path.join(TEXTURE_DIR, "flame.png"), cv2.IMREAD_UNCHANGED)
    if sheet is None:
        raise FileNotFoundError(f"Missing {TEXTURE_DIR}/flame.png")
    rows = FLAME_VARIANTS * FLAME_FRAMES // FLAME_COLUMNS
    height, width = sheet.shape[0] // rows, sheet.shape[1] // FLAME_COLUMNS
    sizes = [(sheet[..., 3].reshape(rows, height, FLAME_COLUMNS, width).swapaxes(1, 2)
              .reshape(FLAME_VARIANTS, FLAME_FRAMES, height, width))]
    for _ in range(3):
        a = sizes[-1].astype(np.uint16)
        sizes.append(((a[..., ::2, ::2] + a[..., 1::2, ::2] + a[..., ::2, 1::2] + a[..., 1::2, 1::2] + 2) // 4).astype(np.uint8))
    return [np.ascontiguousarray(a) for a in sizes]


@lru_cache(maxsize=1)
def _average_pictures() -> np.ndarray:
    return flame_pictures()[2].mean(axis=1, dtype=np.float32) / 255.0


def card_opacity(card: FlameCard, model_height_m: float, time_s: Optional[float], height_px: float) -> np.ndarray:
    """What a flame picture looks like at Unreal's time time_s, or its average over the loop if that isn't known."""
    if time_s is None:
        return _average_pictures()[card.variant]
    # As flame_material in build_level.py does it, in 32 bits like the graphics card.
    f32 = np.float32
    per_s = np.modf(f32(card.variant + flame_frames_per_s(model_height_m) / 100))[0] * f32(100)
    at = np.modf(f32(time_s) * per_s / f32(FLAME_FRAMES) + f32(card.phase))[0] * FLAME_FRAMES
    first, share = int(at) % FLAME_FRAMES, float(at) % 1.0
    size = int(np.clip(math.log2(256 / max(height_px, 1.0)), 0, 3))
    loop = flame_pictures()[size][card.variant]
    return cv2.addWeighted(loop[first], (1 - share) / 255, loop[(first + 1) % FLAME_FRAMES], share / 255, 0, dtype=cv2.CV_32F)


def fire_ids(blocks: Iterable[FlameBlock], depth_m: np.ndarray, eye, target, up, focal_px: float,
             time_s: Optional[float] = None) -> np.ndarray:
    """Index of the visible fire per pixel, -1 where there is none."""
    opacity, ids, _ = visible_flames(blocks, depth_m, eye, target, up, focal_px, time_s)
    return np.where(opacity >= MIN_OPACITY, ids, -1)


def visible_flames(blocks: Iterable[FlameBlock], depth_m: np.ndarray, eye, target, up, focal_px: float,
                   time_s: Optional[float] = None) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """How much the flames cover each pixel (0 to 1), the index of the fire that covers it most, and that fire's depth."""
    height, width = depth_m.shape
    eye = np.asarray(eye, dtype=np.float64)
    forward, right, true_up = get_camera_basis(eye, np.asarray(target, dtype=np.float64), np.asarray(up, dtype=np.float64))
    ids = np.full(depth_m.shape, -1, np.int32)
    strongest, flame_depth = np.zeros(depth_m.shape, np.float32), np.full(depth_m.shape, np.inf, np.float32)
    see_through = np.ones(depth_m.shape, np.float32)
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
            picture = card_opacity(card, model_height_m, time_s, float(v.max() - v.min()))
            rows, cols = picture.shape
            first, last = (cols, 0) if card.mirrored else (0, cols)
            warp = cv2.getPerspectiveTransform(np.float32([[first, rows], [last, rows], [last, 0], [first, 0]]), in_window)
            # Corners count from the edge of a pixel, but OpenCV counts from its middle.
            warp = _HALF_BACK @ warp @ _HALF_ON
            opacity = cv2.warpPerspective(picture, warp, window, flags=cv2.INTER_LINEAR)
            # Depth of the picture's plane along each pixel's ray.
            us = (np.arange(left, end_u) + 0.5 - width / 2) / focal_px
            vs = (np.arange(top, end_v) + 0.5 - height / 2) / focal_px
            facing = us[None] * (right @ toward) - vs[:, None] * (true_up @ toward) + forward @ toward
            with np.errstate(divide="ignore"):
                plane_depth = (corners[0] @ toward) / facing
            part = np.s_[top:end_v, left:end_u]
            opacity = np.where((plane_depth > 0) & (plane_depth < depth_m[part]), opacity, 0.0)
            see_through[part] *= 1.0 - opacity
            stronger = opacity > strongest[part]
            ids[part][stronger] = block.fire_index
            strongest[part][stronger] = opacity[stronger]
            flame_depth[part][stronger] = plane_depth[stronger]
    return 1.0 - see_through, ids, flame_depth
