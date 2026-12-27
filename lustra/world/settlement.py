"""Real roads and buildings around the site, from izmir_map/settlement.json.

Their positions and outlines are real. Heights, roofs and colours aren't in the
data, so those are made up to look like the villages around Izmir.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from functools import lru_cache
from typing import List

import cv2
import numpy as np

CELL_M = 1.0
# The road map holds how far inside a road's edge each point is, up to this far on both sides.
EDGE_RANGE_M = 4.0
OVERHANG_M = 0.5
_FINE = 2  # roads are drawn this many times finer than the map


@dataclass
class Building:
    corners: np.ndarray  # (n, 2), counter-clockwise
    height_m: float  # of the walls
    roof: str  # "hip", "gable" or "flat"
    roof_material: str
    tint: float


class Settlement:
    """Maps are indexed [row, col] from the south-west corner, like Terrain's."""

    def __init__(self, roads: List[dict], outlines: List[np.ndarray], half_size_m: float, seed: int = 0):
        self.half_size_m = half_size_m
        self.paved_m = self._road_map([r for r in roads if r["paved"]])
        self.dirt_m = self._road_map([r for r in roads if not r["paved"]])
        self.buildings = _buildings(outlines, seed)
        n = self._cells
        inside = np.zeros((n, n), np.uint8)
        for b in self.buildings:
            cv2.fillPoly(inside, [np.round((b.corners + half_size_m) / CELL_M - 0.5).astype(np.int32)], 1)
        self.from_building_m = cv2.distanceTransform(1 - inside, cv2.DIST_L2, 5).astype(np.float32) * CELL_M

    @property
    def _cells(self) -> int:
        return int(round(2 * self.half_size_m / CELL_M))

    def _road_map(self, roads) -> np.ndarray:
        """How far inside the nearest road's edge each cell is, in metres. Negative beside the road."""
        n = self._cells * _FINE
        inside = np.full((self._cells, self._cells), -EDGE_RANGE_M, np.float32)
        for width in sorted({r["width_m"] for r in roads}):
            lines = np.ones((n, n), np.uint8)
            for r in roads:
                if r["width_m"] == width:
                    points = (np.array(r["line"]) + self.half_size_m) / CELL_M * _FINE - 0.5
                    cv2.polylines(lines, [np.round(points * 16).astype(np.int32)], False, 0, 1, cv2.LINE_8, 4)
            away = cv2.distanceTransform(lines, cv2.DIST_L2, 5) * CELL_M / _FINE
            away = cv2.resize(away, (self._cells, self._cells), interpolation=cv2.INTER_AREA)
            np.maximum(inside, width / 2 - away, out=inside)
        return np.clip(inside, -EDGE_RANGE_M, EDGE_RANGE_M)

    def _at(self, grid, x, y):
        last = grid.shape[0] - 1
        col = np.clip(np.floor((np.asarray(x) + self.half_size_m) / CELL_M), 0, last).astype(int)
        row = np.clip(np.floor((np.asarray(y) + self.half_size_m) / CELL_M), 0, last).astype(int)
        return grid[row, col]

    def on_road(self, x, y, paved: bool, margin_m: float = 0.0):
        """Whether points are on a paved road or a dirt track, or closer than margin_m to one."""
        return self._at(self.paved_m if paved else self.dirt_m, x, y) > -margin_m

    def on_building(self, x, y, margin_m: float = 0.0):
        return self._at(self.from_building_m, x, y) <= margin_m

    def road_picture(self) -> np.ndarray:
        """The two road maps for the ground's material, north at the top: red paved, green dirt."""
        def coded(inside_m):
            return np.round(255 * (0.5 + inside_m / (2 * EDGE_RANGE_M))).astype(np.uint8)
        return np.dstack([np.zeros(self.paved_m.shape, np.uint8), coded(self.dirt_m), coded(self.paved_m)])[::-1]


def _buildings(outlines, seed: int) -> List[Building]:
    rng = np.random.default_rng(seed)
    made = []
    for corners in outlines:
        area = cv2.contourArea(np.float32(corners))
        middle, size, angle = cv2.minAreaRect(np.float32(corners))
        boxy = area > 0.8 * size[0] * size[1]
        pick, tint = rng.random(), rng.uniform(0.8, 1.1)
        if area > 350 or area < 25:  # a barn, workshop or shed
            roof, material, height = ("gable" if boxy else "flat"), "RoofMetal", (5.0 if area > 350 else 2.4)
        elif boxy and pick < 0.75:
            roof, material, height = ("hip" if pick < 0.5 else "gable"), "RoofTiles", 3.0
        else:
            roof, material, height = "flat", "RoofConcrete", 3.2
        if 90 < area <= 350 and rng.random() < 0.5:
            height *= 2
        if roof != "flat":
            corners = cv2.boxPoints((middle, size, angle))
        corners = np.asarray(corners, float)
        x, y = corners.T
        if np.sum(x * np.roll(y, -1) - y * np.roll(x, -1)) < 0:
            corners = corners[::-1]
        made.append(Building(corners, height, roof, material, tint))
    return made


@lru_cache(maxsize=1)
def load_settlement(path: str, half_size_m: float) -> Settlement:
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    return Settlement(data["roads"], [np.array(b, float) for b in data["buildings"]], half_size_m)
