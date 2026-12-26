"""The level's models, built in code: ground, Turkish red pine, shrubs, grass, flames and smoke.

Lengths are metres, x east, y north, z up. ``python -m lustra.world.export``
writes them to .glb files, and unreal_project/Scripts/build_level.py imports those.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Dict, List, Optional, Sequence

import numpy as np

from .layout import FLAME_BLOCK_M, SMOKE_BLOCK_M
from .terrain import DATA_DIR, FAR_CELL_M, FAR_HALF_SIZE_M, Terrain, _read

GROUND_TILES = 8  # per side
PINE_VARIANTS = 4
PINE_HEIGHT_M = 10.0  # of every pine model; the level scales them to the measured canopy height
SHRUB_HEIGHT_M = 1.6
GRASS_HEIGHT_M = 0.7


@dataclass
class Mesh:
    """Triangles of one material. ``uvs`` holds one or more texture coordinate sets, v growing upwards."""

    material: str
    positions: np.ndarray  # (n, 3)
    normals: np.ndarray  # (n, 3)
    uvs: List[np.ndarray]  # each (n, 2)
    triangles: np.ndarray  # (m, 3)


def merge(meshes: Sequence[Mesh]) -> Mesh:
    offsets = np.cumsum([0] + [len(m.positions) for m in meshes[:-1]])
    return Mesh(
        meshes[0].material,
        np.concatenate([m.positions for m in meshes]),
        np.concatenate([m.normals for m in meshes]),
        [np.concatenate(sets) for sets in zip(*(m.uvs for m in meshes))],
        np.concatenate([m.triangles + o for m, o in zip(meshes, offsets)]),
    )


def _unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


# --- Ground -----------------------------------------------------------------

def _grid_mesh(x: np.ndarray, y: np.ndarray, z: np.ndarray, normals: np.ndarray, material: str) -> Mesh:
    rows, cols = z.shape
    corner = np.arange(rows * cols).reshape(rows, cols)
    sw, se, nw, ne = (corner[a, b].ravel() for a in (slice(None, -1), slice(1, None))
                      for b in (slice(None, -1), slice(1, None)))
    # The diagonal runs from south-west to north-east, as in Terrain.height.
    triangles = np.concatenate([np.stack([sw, se, ne], -1), np.stack([sw, ne, nw], -1)])
    gx, gy = np.meshgrid(x, y)
    positions = np.stack([gx, gy, z], -1).reshape(-1, 3)
    return Mesh(material, positions, normals.reshape(-1, 3), [positions[:, :2] / 1000.0], triangles)


def _surface_normals(z: np.ndarray, cell_m: float) -> np.ndarray:
    dz_dy, dz_dx = np.gradient(z, cell_m)
    return _unit(np.stack([-dz_dx, -dz_dy, np.ones_like(z)], -1))


def ground_tiles(terrain: Terrain) -> Dict[str, Mesh]:
    """The detailed ground, split so Unreal can skip the parts out of view."""
    z = terrain.heights_m
    normals = _surface_normals(z, terrain.cell_m)
    line = np.arange(z.shape[0]) * terrain.cell_m - terrain.half_size_m
    step = (z.shape[0] - 1) // GROUND_TILES
    tiles = {}
    for r in range(GROUND_TILES):
        for c in range(GROUND_TILES):
            part = np.s_[r * step:(r + 1) * step + 1, c * step:(c + 1) * step + 1]
            tiles[f"SM_LustraGround_{r}_{c}"] = _grid_mesh(line[part[1]], line[part[0]], z[part], normals[part], "Ground")
    return tiles


def far_ground(terrain: Terrain) -> Mesh:
    """Coarse real terrain around the detailed square, lowered slightly where the two overlap."""
    z = _read("far_elevation_dm.png") / 10.0 - terrain.origin_elevation_m
    line = np.arange(z.shape[0]) * FAR_CELL_M - FAR_HALF_SIZE_M
    gx, gy = np.meshgrid(line, line)
    edge = np.maximum(np.abs(gx), np.abs(gy))
    # Meet the detailed ground at its edge, and duck under it inside.
    blend = np.clip((edge - terrain.half_size_m) / 512.0, 0.0, 1.0)
    z = np.where(edge <= terrain.half_size_m, terrain.height(gx, gy) - 12.0 * (edge < terrain.half_size_m),
                 blend * z + (1 - blend) * terrain.height(gx, gy))
    mesh = _grid_mesh(line, line, z, _surface_normals(z, FAR_CELL_M), "FarGround")
    centers = mesh.positions[mesh.triangles][:, :, :2].mean(axis=1)
    mesh.triangles = mesh.triangles[np.abs(centers).max(axis=1) > terrain.half_size_m - 2 * FAR_CELL_M]
    return mesh


# --- Plants -----------------------------------------------------------------

def _tube(points: np.ndarray, radii: np.ndarray, sides: int, material: str, bark_tile_m: float = 1.2) -> Mesh:
    axis = _unit(np.gradient(points, axis=0))
    helper = np.where(np.abs(axis[:, 2:]) > 0.9, [[1.0, 0, 0]], [[0, 0, 1.0]])
    side = _unit(np.cross(axis, helper))
    other = np.cross(axis, side)
    angle = np.linspace(0, 2 * np.pi, sides + 1)
    normals = np.cos(angle)[None, :, None] * side[:, None] + np.sin(angle)[None, :, None] * other[:, None]
    positions = points[:, None] + normals * radii[:, None, None]
    along = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]) / bark_tile_m
    uv = np.stack(np.broadcast_arrays((angle / (2 * np.pi))[None], along[:, None]), -1)
    corner = np.arange(len(points) * (sides + 1)).reshape(len(points), sides + 1)
    a, b, c, d = corner[:-1, :-1].ravel(), corner[:-1, 1:].ravel(), corner[1:, 1:].ravel(), corner[1:, :-1].ravel()
    triangles = np.concatenate([np.stack([a, b, c], -1), np.stack([a, c, d], -1)])
    return Mesh(material, positions.reshape(-1, 3), normals.reshape(-1, 3), [uv.reshape(-1, 2)], triangles)


def _cards(roots, ups, sides, lengths, widths, crown_center, material: str, rng) -> Mesh:
    """Leafy quads growing from roots; one of the texture's four sprays on each."""
    n = len(roots)
    half = sides * (np.asarray(widths) / 2)[:, None]
    tip = ups * np.asarray(lengths)[:, None]
    corners = np.stack([roots - half, roots + half, roots + half + tip, roots - half + tip], 1)
    # Normals point away from the crown's middle, so the whole crown is lit like one round body.
    normals = _unit(_unit(corners - crown_center) + [0, 0, 0.35])
    cell = rng.integers(0, 4, n)
    base = np.stack([cell % 2, cell // 2], -1)[:, None] * 0.5
    uv = base + np.array([[0, 0], [1, 0], [1, 1], [0, 1]]) * 0.498 + 0.001
    first = np.arange(n)[:, None] * 4
    triangles = np.concatenate([first + [0, 1, 2], first + [0, 2, 3]])
    return Mesh(material, corners.reshape(-1, 3), normals.reshape(-1, 3), [uv.reshape(-1, 2)], triangles)


def pine(variant: int, level: int) -> List[Mesh]:
    """Turkish red pine: bare reddish trunk, open rounded crown. Level 0 is the most detailed of three."""
    rng = np.random.default_rng(50 + variant)
    crown_base = (0.30, 0.38, 0.45, 0.34)[variant]
    crown_radius = (2.4, 2.8, 2.5, 2.1)[variant]
    top = PINE_HEIGHT_M * 0.95
    heights = np.linspace(0, top, 9)
    lean = np.cumsum(rng.normal(0, 0.09, (9, 2)), axis=0)
    lean -= lean[0]
    trunk = np.column_stack([lean, heights])
    trunk[0, 2] = -0.6  # the ground slopes, so start below it
    radii = np.interp(heights, [0, 0.4, top], [0.20, 0.15, 0.025])
    # Every level draws the same random tree, only with fewer pieces of it.
    branches = []
    count = 46
    for i in range(count):
        t = crown_base + (0.97 - crown_base) * ((i + rng.uniform(0, 0.8)) / count) ** 0.9
        relative = (t - crown_base) / (1 - crown_base)
        spread = crown_radius * (np.sin(np.pi * np.clip(0.20 + 0.72 * relative, 0, 1)) ** 0.75) * rng.uniform(0.72, 1.15)
        turn = i * 2.4 + rng.uniform(-0.4, 0.4)
        rise = np.interp(relative, [0, 1], [0.12, 1.0]) + rng.uniform(-0.1, 0.15)
        start = np.array([np.interp(t * top / 0.95, heights, trunk[:, k]) for k in (0, 1)] + [t * PINE_HEIGHT_M * 0.95])
        out = np.array([np.cos(turn), np.sin(turn), 0.0])
        s = np.linspace(0, 1, 4)[:, None]
        branches.append(start + out * spread * s + np.array([0, 0, 1.0]) * spread * rise * (0.35 * s + 0.65 * s ** 2) * 0.75)
    per_branch = (12, 4, 1)[level]
    size = (0.80, 1.40, 2.8)[level]
    kept = branches[::(1, 1, 2)[level]]
    roots, ups, sides, lengths = [], [], [], []
    for points in kept:
        for j in range(per_branch):
            s = rng.uniform(0.25, 0.95) if j else (0.80 if level < 2 else 0.45)
            at = np.array([np.interp(s * 3, range(4), points[:, k]) for k in range(3)])
            along = _unit(points[-1] - points[0])
            up = _unit(along + rng.normal(0, 0.45, 3) + [0, 0, 0.35])
            side = _unit(np.cross(up, rng.normal(0, 1, 3)))
            length = size * rng.uniform(0.8, 1.2)
            roots.append(at - up * length * 0.35)
            ups.append(up)
            sides.append(side)
            lengths.append(length)
    lengths = np.array(lengths)
    center = np.array([*lean[-3:].mean(axis=0), PINE_HEIGHT_M * (crown_base + 0.9) / 2 - 0.8])
    leaves = _cards(np.array(roots), np.array(ups), np.array(sides), lengths, lengths * 0.95, center, "PineNeedles", rng)
    keep = (slice(None), slice(None, None, 2), [0, 4, 8])[level]
    wood = [_tube(trunk[keep], radii[keep], (8, 5, 3)[level], "PineBark")]
    if level == 0:
        wood += [_tube(b, np.array([0.045, 0.035, 0.022, 0.008]), 4, "PineBark") for b in branches]
    return [merge(wood), leaves]


def _bush(material: str, height: float, width: float, cards: int, seed: int) -> List[Mesh]:
    rng = np.random.default_rng(seed)
    turn = np.arange(cards) * np.pi / cards + rng.uniform(0, 0.4, cards)
    sides = np.column_stack([np.cos(turn), np.sin(turn), np.zeros(cards)])
    out = np.column_stack([-np.sin(turn), np.cos(turn), np.zeros(cards)]) * rng.uniform(-0.45, 0.45, (cards, 1))
    ups = _unit(out + [0, 0, 1.0])
    roots = out * width * 0.4 + [0, 0, -0.1 * height]
    lengths = height * 1.1 * rng.uniform(0.75, 1.05, cards)
    return [_cards(roots, ups, sides, lengths, width * rng.uniform(0.8, 1.1, cards), np.array([0, 0, -0.3 * height]),
                   material, rng)]


# --- Fire and smoke ---------------------------------------------------------

@dataclass(frozen=True)
class FlameCard:
    """One upright flame picture, turned towards the camera by its material."""

    x: float
    y: float
    width: float
    bottom: float  # this and the height are for a block whose flames are 1 m high
    height: float
    phase: float


@lru_cache(maxsize=None)
def flame_cards(is_tall: bool) -> List[FlameCard]:
    """The pictures in one block of flames. lustra.sim.fire_mask uses the same list."""
    rng = np.random.default_rng(7 if is_tall else 8)
    per_side, width = (2, 7.0) if is_tall else (3, 4.2)
    pitch = FLAME_BLOCK_M / per_side
    # The flames fill about three quarters of their picture, so the pictures are higher than the flames.
    cards = []
    for i in range(per_side):
        for j in range(per_side):
            x, y = (((k + 0.5) * pitch - FLAME_BLOCK_M / 2 + rng.uniform(-0.25, 0.25) * pitch) for k in (i, j))
            cards.append(FlameCard(float(x), float(y), width * float(rng.uniform(0.85, 1.15)),
                                   -0.08, float(rng.uniform(0.95, 1.4)), float(rng.random())))
    return cards


def _pictures(centers, widths, heights, bottoms, extra: np.ndarray, material: str) -> Mesh:
    """Quads facing east. The second UV set holds each corner's (sideways, up) offset, the third ``extra``."""
    n = len(centers)
    u = np.array([0, 1, 1, 0.0])
    v = np.array([0, 0, 1, 1.0])
    sideways = (u - 0.5)[None] * np.asarray(widths)[:, None]
    up = np.asarray(bottoms)[:, None] + v[None] * np.asarray(heights)[:, None]
    positions = np.repeat(np.asarray(centers, float)[:, None], 4, 1)
    positions[..., 1] += sideways
    positions[..., 2] += up
    first = np.arange(n)[:, None] * 4
    return Mesh(
        material, positions.reshape(-1, 3), np.tile([1.0, 0, 0], (n * 4, 1)),
        [np.tile(np.stack([u, v], -1), (n, 1)), np.stack([sideways, up], -1).reshape(-1, 2),
         np.repeat(np.asarray(extra, float), 4, 0)],
        np.concatenate([first + [0, 1, 2], first + [0, 2, 3]]),
    )


def flames(is_tall: bool) -> List[Mesh]:
    cards = flame_cards(is_tall)
    return [_pictures([(c.x, c.y, 0) for c in cards], [c.width for c in cards], [c.height for c in cards],
                      [c.bottom for c in cards], np.array([(c.phase, 0) for c in cards]), "Flame")]


def smoke() -> List[Mesh]:
    """Puffs that its material sends up and downwind (east) in a loop."""
    rng = np.random.default_rng(9)
    n = 14
    reach = SMOKE_BLOCK_M * 0.35
    centers = np.column_stack([rng.uniform(-reach, reach, n), rng.uniform(-reach, reach, n), np.zeros(n)])
    phases = (np.arange(n) + rng.uniform(0, 0.6, n)) / n
    return [_pictures(centers, np.ones(n), np.ones(n), np.full(n, -0.5), np.column_stack([phases, rng.random(n)]), "Smoke")]


# --- All of it --------------------------------------------------------------

def all_models(terrain: Terrain) -> Dict[str, List[Mesh]]:
    models: Dict[str, List[Mesh]] = {name: [tile] for name, tile in ground_tiles(terrain).items()}
    models["SM_LustraFarGround"] = [far_ground(terrain)]
    for variant in range(PINE_VARIANTS):
        for level in range(3):
            models[f"SM_LustraPine{variant}_LOD{level}"] = pine(variant, level)
    models["SM_LustraShrub"] = _bush("Maquis", SHRUB_HEIGHT_M, 2.0, 7, 60)
    models["SM_LustraGrass"] = _bush("GrassTuft", GRASS_HEIGHT_M, 1.0, 3, 61)
    models["SM_LustraFlameTall"] = flames(True)
    models["SM_LustraFlameLow"] = flames(False)
    models["SM_LustraSmoke"] = smoke()
    return models


# Material name -> texture files in izmir_map, for the materials that are a plain surface.
SURFACE_TEXTURES: Dict[str, Optional[str]] = {
    "PineNeedles": "pine_needles.png", "PineBark": "pine_bark.jpg", "Maquis": "maquis.png",
    "GrassTuft": "grass_tuft.png", "Flame": "flame.png", "Smoke": "smoke.png",
    "Ground": None, "FarGround": None,
}
TEXTURE_DIR = DATA_DIR
