"""Write everything Unreal needs to build the level into a folder.

    python -m lustra.world.export OUTPUT_DIR

Unreal's own Python has no NumPy, so the models and plant positions are worked
out here and unreal_project/Scripts/build_level.py only imports the files.
"""

from __future__ import annotations

import json
import os
import sys

import cv2
import numpy as np

from ..sim.clock import CLOCK_CELLS, CLOCK_FAR_M, CLOCK_NEAR_M
from ..sim.config import StereoCameraConfig
from .glb import build_glb
from .layout import FLAME_COLUMNS, FLAME_FRAMES, FLAME_VARIANTS, SMOKE_LIFE_S
from .models import SURFACE_TEXTURES, TEXTURE_DIR, all_models, clock, plant_height_m
from .plants import place_plants
from .settlement import EDGE_RANGE_M
from .terrain import BARE, BUILT, FAR_HALF_SIZE_M, FOREST, SHRUB, load_izmir


def ground_weights(terrain) -> np.ndarray:
    """Which ground texture shows where, north at the top: red needle litter, green dry grass, blue bare soil."""
    cover = terrain.cover[:-1, :-1]
    litter = np.isin(cover, (FOREST,)) + 0.35 * (cover == SHRUB)
    soil = np.isin(cover, (BARE, BUILT)) + 0.2 * (cover == SHRUB)
    if terrain.settlement is not None:  # trodden ground around the houses
        line = (np.arange(cover.shape[0]) + 0.5) * terrain.cell_m - terrain.half_size_m
        yard = terrain.settlement.on_building(*np.meshgrid(line, line), margin_m=5.0)
        litter, soil = np.where(yard, 0.0, litter), np.where(yard, 0.7, soil)
    grass = np.clip(1.0 - litter - soil, 0, 1)
    weights = cv2.GaussianBlur(np.dstack([soil, grass, litter]).astype(np.float32), (0, 0), 0.7)
    return np.round(255 * weights[::-1]).astype(np.uint8)


def export(output_dir: str) -> None:
    terrain = load_izmir()
    os.makedirs(output_dir, exist_ok=True)
    models = {**all_models(terrain), "SM_LustraClock": clock(CLOCK_CELLS)}
    camera = StereoCameraConfig()
    for name, meshes in models.items():
        with open(os.path.join(output_dir, f"{name}.glb"), "wb") as f:
            f.write(build_glb(name, meshes))
    cv2.imwrite(os.path.join(output_dir, "ground_weights.png"), ground_weights(terrain))
    cv2.imwrite(os.path.join(output_dir, "roads.png"), terrain.settlement.road_picture())
    counts = {}
    for name, plants in place_plants(terrain).items():
        rows = np.column_stack([plants.positions, np.degrees(plants.yaws_rad), plants.scales]).astype("<f4")
        rows.tofile(os.path.join(output_dir, f"{name}.instances"))
        counts[name] = len(rows)
    sheet = cv2.imread(os.path.join(TEXTURE_DIR, SURFACE_TEXTURES["Flame"]), cv2.IMREAD_UNCHANGED)
    with open(os.path.join(output_dir, "level.json"), "w", encoding="utf-8") as f:
        json.dump({
            "models": {name: [m.material for m in meshes] for name, meshes in models.items()},
            "instances": counts,
            "surface_textures": SURFACE_TEXTURES,
            "pine_height_m": plant_height_m("PineTall0"),
            "texture_dir": TEXTURE_DIR,
            "flame_frames": FLAME_FRAMES,
            "flame_columns": FLAME_COLUMNS,
            "flame_frame_px": [sheet.shape[1] // FLAME_COLUMNS, sheet.shape[0] * FLAME_COLUMNS // (FLAME_VARIANTS * FLAME_FRAMES)],
            "flame_variants": FLAME_VARIANTS,
            "smoke_life_s": SMOKE_LIFE_S,
            "clock": {
                "cells": CLOCK_CELLS, "near_m": CLOCK_NEAR_M, "far_m": CLOCK_FAR_M, "strip_px": camera.clock_strip_px,
                "width_px": camera.depth_width, "height_px": camera.height, "focal_px": camera.focal_px,
            },
            "half_size_m": terrain.half_size_m,
            "road_edge_range_m": EDGE_RANGE_M,
            "far_half_size_m": FAR_HALF_SIZE_M,
        }, f, indent=1)
    print(f"Wrote {len(models)} models and {sum(counts.values())} plants to {output_dir}: {counts}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: python -m lustra.world.export OUTPUT_DIR")
    export(sys.argv[1])
