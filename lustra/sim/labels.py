"""Training labels for a picture: one layer per question, because a pixel can answer several.

Dry grass can be burnt, and flames can stand in smoke. The layers therefore stay
separate, and whoever trains a model picks the ones to use and how to combine them:

flames      the flames cover the pixel, and smoke doesn't hide them
smoke       smoke covers the pixel
burnt       the surface behind any flames and smoke is burnt, ground and plants alike
dry         that surface is a dry bush, a tuft of dry grass or ground covered in dry grass
fuel        what that surface is made of: a number from FUELS

The surface comes from the depth image: a point on the ground takes the ground's
cover, and a point above it the plant that stands there.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import numpy as np
from scipy.spatial import cKDTree

from ..vision.geometry import get_camera_basis
from ..world.fires import BurningScene
from ..world.layout import SCORCH_BLOCK_M
from ..world.models import plant_size_m
from ..world.plants import place_plants
from ..world.settlement import OVERHANG_M
from ..world.terrain import BARE, BUILT, FOREST, GRASS, SHRUB, Terrain
from .fire_mask import MIN_OPACITY, visible_flames
from .smoke_mask import visible_smoke

FUELS = ("none", "grass", "shrub", "pine", "litter", "bare", "built")  # "none" is sky, and ground beyond the depth camera's range
# "built" is houses and paved roads; dirt tracks are "bare".
# "litter" is the needles and dead wood on the forest floor, which looks like soil from above.
GRASS_FUEL, SHRUB_FUEL, PINE_FUEL, LITTER_FUEL, BARE_FUEL, BUILT_FUEL = range(1, 7)

MIN_SMOKE_OPACITY = 0.35
# Flames behind more smoke than this can't be made out.
MAX_SMOKE_BEFORE_FLAMES = 0.75
MIN_SCORCH = 0.45
# The decal that blackens the ground (scorch_blueprint in build_level.py) is larger than its block and fades out.
_SCORCH_DECAL_M, _SCORCH_FADE = 22.0, 0.2
_TRUNK_M = 0.3
# Where the crown starts, as a share of the height. Only the trunk is below it, and any shrubs that grow there.
_CROWN_BASE = {"PineTall": 0.25, "PineYoung": 0.05}
_PLANT_FOOT_M = 0.25  # lower than this above the ground counts as ground

_GROUND_FUEL = {FOREST: LITTER_FUEL, SHRUB: SHRUB_FUEL, GRASS: GRASS_FUEL, BARE: BARE_FUEL, BUILT: BARE_FUEL}  # yards
_PLANT_KINDS = (("PineTall", PINE_FUEL, False), ("PineYoung", PINE_FUEL, False), ("Shrub", SHRUB_FUEL, False), ("DryBush", SHRUB_FUEL, True),
                ("GrassTuft", GRASS_FUEL, True), ("GrassPatch", GRASS_FUEL, True), ("Rock", BARE_FUEL, False), ("FallenTrunk", LITTER_FUEL, False))


@dataclass
class Labels:
    flames: np.ndarray  # bool
    smoke: np.ndarray  # bool
    burnt: np.ndarray  # bool
    dry: np.ndarray  # bool
    fuel: np.ndarray  # uint8, a number from FUELS

    def layers(self) -> Dict[str, np.ndarray]:
        return {name: np.asarray(getattr(self, name)) for name in ("flames", "smoke", "burnt", "dry", "fuel")}


class Labeller:
    def __init__(self, terrain: Terrain):
        self.terrain = terrain
        plants = place_plants(terrain)
        self._kinds = []
        for kind, fuel, dry in _PLANT_KINDS:
            positions, sizes = [], []
            for name, group in plants.items():
                if name.startswith(f"SM_Lustra{kind}"):
                    radius, height = plant_size_m(name[len("SM_Lustra"):])
                    positions.append(group.positions[:, :2])
                    sizes.append(np.column_stack([radius * group.scales[:, 0], height * group.scales[:, 2]]))
            self._kinds.append((cKDTree(np.concatenate(positions)), np.concatenate(sizes), fuel, dry))

    def label(self, frame, scene: BurningScene, focal_px: float, max_depth_m: float, wind_toward_rad: float,
              lean: float = 1.0) -> Labels:
        """Labels for the left picture of a StereoFrame that shows the scene."""
        if frame.time_s is None:
            raise ValueError("The level has no clock, so its labels can't be exact. Build it again.")
        view = (frame.left_eye, frame.left_target, frame.up, focal_px)
        depth = np.minimum(frame.left_depth_m, max_depth_m)
        flames, _, flame_depth = visible_flames(scene.flames.values(), depth, *view, frame.time_s)
        smoke, before_flames = visible_smoke(
            scene.smoke.values(), depth, flame_depth, *view, frame.time_s, wind_toward_rad, lean)
        points, found = self.points(frame, focal_px)
        fuel, dry = np.zeros(depth.shape, np.uint8), np.zeros(depth.shape, bool)
        fuel[found], dry[found] = self.surface(points)
        burnt = np.zeros(depth.shape, bool)
        # The soot stays off the houses.
        burnt[found] = (scorch(scene.scorched.values(), points) >= MIN_SCORCH) & ~self._on_building(points)
        return Labels((flames >= MIN_OPACITY) & (before_flames <= MAX_SMOKE_BEFORE_FLAMES),
                      smoke >= MIN_SMOKE_OPACITY, burnt, dry, fuel)

    @staticmethod
    def points(frame, focal_px):
        depth = frame.left_depth_m
        found = np.isfinite(depth)
        forward, right, up = get_camera_basis(frame.left_eye, frame.left_target, frame.up)
        rows, cols = np.nonzero(found)
        x = (cols + 0.5 - depth.shape[1] / 2) / focal_px
        y = (rows + 0.5 - depth.shape[0] / 2) / focal_px
        rays = forward + x[:, None] * right - y[:, None] * up
        return frame.left_eye + rays * depth[found][:, None], found

    def _on_building(self, points: np.ndarray) -> np.ndarray:
        if self.terrain.settlement is None:
            return np.zeros(len(points), bool)
        above = points[:, 2] - self.terrain.height(points[:, 0], points[:, 1])
        return self.terrain.settlement.on_building(points[:, 0], points[:, 1], OVERHANG_M + 0.5) & (above > _PLANT_FOOT_M)

    def surface(self, points: np.ndarray):
        """Fuel, and whether it is dry, of points (n, 3) on the ground or on plants."""
        cover = self.terrain.cover_at(points[:, 0], points[:, 1])
        fuel = np.array([_GROUND_FUEL[c] for c in range(5)], np.uint8)[cover]
        dry = cover == GRASS
        above = points[:, 2] - self.terrain.height(points[:, 0], points[:, 1])
        building = self._on_building(points)
        if self.terrain.settlement is not None:
            for paved, kind in ((False, BARE_FUEL), (True, BUILT_FUEL)):
                road = self.terrain.settlement.on_road(points[:, 0], points[:, 1], paved) & (above <= _PLANT_FOOT_M)
                fuel[road], dry[road] = kind, False
            fuel[building], dry[building] = BUILT_FUEL, False
        plant = np.nonzero((above > _PLANT_FOOT_M) & ~building)[0]
        if not len(plant):
            return fuel, dry
        # The plant whose outline reaches the point best: how far out it is as a share of the plant's size.
        fits = []
        for (kind, _, _), (tree, sizes, _, _) in zip(_PLANT_KINDS, self._kinds):
            distance, nearest = tree.query(points[plant, :2], k=1, workers=-1)
            radius, height = sizes[nearest].T
            fit = np.maximum(distance / radius, above[plant] / height)
            under_crown = above[plant] < _CROWN_BASE.get(kind, 0.0) * height
            fit = np.where(under_crown, np.maximum(fit, distance / _TRUNK_M), fit)
            fits.append(fit)
        best = np.argmin(fits, axis=0)
        fuel[plant] = np.array([k[2] for k in self._kinds], np.uint8)[best]
        dry[plant] = np.array([k[3] for k in self._kinds])[best]
        return fuel, dry


def scorch(blocks, points: np.ndarray) -> np.ndarray:
    """How strongly each point is blackened (0 to 1) by the burnt blocks around it."""
    blocks = np.array(list(blocks), dtype=float).reshape(-1, 3)
    clear = np.ones(len(points))
    if not len(blocks) or not len(points):
        return 1 - clear
    # Blocks lie on a grid, so look up the nine around each point.
    cells = {tuple(c) for c in np.floor(blocks[:, :2] / SCORCH_BLOCK_M).astype(int)}
    low = np.array([min(c[i] for c in cells) for i in (0, 1)]) - 2
    size = np.array([max(c[i] for c in cells) for i in (0, 1)]) - low + 3
    burnt = np.zeros(size, bool)
    burnt[tuple((np.array(sorted(cells)) - low).T)] = True
    home = np.floor(points[:, :2] / SCORCH_BLOCK_M).astype(int)
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            cell = home + (dx, dy)
            at = cell - low
            inside = ((at >= 0) & (at < size)).all(axis=1)
            there = np.zeros(len(points), bool)
            there[inside] = burnt[tuple(at[inside].T)]
            offset = np.abs(points[there, :2] - (cell[there] + 0.5) * SCORCH_BLOCK_M) / _SCORCH_DECAL_M
            t = np.clip((0.5 - offset) / _SCORCH_FADE, 0, 1)
            edge = t * t * (3 - 2 * t)
            clear[there] *= 1 - 0.9 * edge[:, 0] * edge[:, 1]
    return 1 - clear
