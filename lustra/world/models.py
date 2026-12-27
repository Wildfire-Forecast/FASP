"""The level's models, ground, scanned plants and rocks, flames and smoke.

Lengths are metres, x east, y north, z up. ``python -m lustra.world.export``
writes them to .glb files, and unreal_project/Scripts/build_level.py imports those.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .fires import FlameBlock
from .layout import FLAME_BLOCK_M, FLAME_HEIGHTS_M, FLAME_LINE_HEIGHTS_M, FLAME_LINE_M, FLAME_VARIANTS, SMOKE_BLOCK_M
from .settlement import OVERHANG_M
from .terrain import DATA_DIR, FAR_CELL_M, FAR_HALF_SIZE_M, Terrain, _read

GROUND_TILES = 8  # per side
TALL_PINES = ("PineTall0", "PineTall1", "PineTall2")
YOUNG_PINES = ("PineYoung0", "PineYoung1", "PineYoung2")
SHRUBS = ("Shrub0", "Shrub1", "Shrub2")
PLANTS = (*TALL_PINES, *YOUNG_PINES, *SHRUBS, "DryBush", "GrassTuft", "GrassPatch")
GRASS_PATCH_M = 3.0
SOLIDS = ("Rock", "FallenTrunk")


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


@lru_cache(maxsize=None)
def _scan(name: str) -> Dict[str, np.ndarray]:
    """A plant, rock or log made by izmir_map/make_plant_models.py."""
    with np.load(os.path.join(DATA_DIR, "plants", f"{name}.npz")) as data:
        return dict(data)


def plant_height_m(name: str) -> float:
    return float(_scan(name)["height_m"])


def plant_size_m(name: str) -> Tuple[float, float]:
    """Radius and height of a plant, rock or log."""
    if name == "GrassPatch":
        [patch] = _grass_patch(0)
        return GRASS_PATCH_M / 2, float(patch.positions[:, 2].max())
    scan = _scan(name)
    points = scan["cards0" if "cards0" in scan else "positions"].reshape(-1, 3)
    return float(np.hypot(points[:, 0], points[:, 1]).max()), float(points[:, 2].max())


def _grass_patch(level: int) -> List[Mesh]:
    """Tufts of dry grass over a square, thinning out at its edges. The tufts are those of GrassTuft."""
    rng = np.random.default_rng(5)
    [tuft] = plant("GrassTuft", 0)
    count = 34
    place = rng.normal(0, 0.27, (count, 2)).clip(-0.55, 0.55) * GRASS_PATCH_M
    turn, size = rng.uniform(0, 2 * np.pi, count), rng.uniform(0.7, 1.7, count)
    tufts = []
    # Simpler patches have fewer, larger tufts, so that they cover as much.
    for k in range((count, count // 2, count // 4)[level]):
        c, s = np.cos(turn[k]), np.sin(turn[k])
        larger = size[k] * (1.0, 1.35, 1.8)[level]
        points = tuft.positions @ np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]]) * [larger, larger, min(larger, 1.5)]
        tufts.append(Mesh("GrassTuft", points + [*place[k], -0.03], tuft.normals, tuft.uvs, tuft.triangles))
    return [merge(tufts)]


def plant(name: str, level: int) -> List[Mesh]:
    """A scanned plant as cards with pictures of its twigs, and a trunk. Level 0 is the most detailed of three."""
    if name == "GrassPatch":
        return _grass_patch(level)
    scan = _scan(name)
    corners, uvs = scan[f"cards{level}"], scan[f"uvs{level}"]
    height = plant_height_m(name)
    # Normals point away from the crown's middle, so the whole crown is lit like one round body.
    # Grass is lit like the ground under it.
    outwards = _unit(corners - [0, 0, 0.55 * height]) if name != "GrassTuft" else np.zeros_like(corners)
    normals = _unit(outwards + [0, 0, 0.35])
    first = np.arange(len(corners))[:, None] * 4
    triangles = np.concatenate([first + [0, 1, 2], first + [0, 2, 3]])
    leaves = Mesh(name, corners.reshape(-1, 3), normals.reshape(-1, 3), [uvs.reshape(-1, 2)], triangles)
    if level == 2 or "trunk" not in scan:
        return [leaves]
    line = scan["trunk"].astype(float)[::(1, 3)[level]].copy()
    line[0, 2] = -0.6  # the ground slopes, so start below it
    return [_tube(line[:, :3], line[:, 3], (8, 5)[level], "PineBark"), leaves]


def solid(name: str) -> List[Mesh]:
    scan = _scan(name)
    return [Mesh(name, scan["positions"], scan["normals"], [scan["uvs"]], scan["triangles"])]


# --- Houses -----------------------------------------------------------------

_FOUNDATION_M = 1.5  # walls start this far below the lowest corner's ground
_ROOF_PITCH = 0.45  # rise over run
_TILE_M = {"RoofTiles": 2.4, "RoofMetal": 2.0, "RoofConcrete": 6.0, "Wall": 3.0}
_WINDOW_TINT = 0.12


class _Faces:
    """Flat faces of one material. The second UV set's u holds how bright the face is."""

    def __init__(self, material: str):
        self.material, self.parts = material, []

    def add(self, corners, along, tint: float) -> None:
        """A convex face, counter-clockwise from outside. ``along`` is the direction the picture's u axis follows."""
        corners, along = np.asarray(corners, float), _unit(np.asarray(along, float))
        normal = _unit(np.cross(corners[1] - corners[0], corners[2] - corners[0]))
        up = np.cross(normal, along)
        uv = np.column_stack([corners @ along, corners @ up]) / _TILE_M[self.material]
        n = len(corners)
        self.parts.append(Mesh(self.material, corners, np.tile(normal, (n, 1)), [uv - np.floor(uv.min(axis=0)), np.tile([tint, 0.0], (n, 1))],
                               np.array([[0, i, i + 1] for i in range(1, n - 1)])))


def houses(terrain: Terrain) -> List[Mesh]:
    """Every building of the settlement, standing on the ground."""
    faces = {name: _Faces(name) for name in _TILE_M}
    up = np.array([0, 0, 1.0])
    for b in terrain.settlement.buildings:
        ground = terrain.height(b.corners[:, 0], b.corners[:, 1])
        low, eaves = float(np.min(ground)) - _FOUNDATION_M, float(np.max(ground)) + b.height_m

        def raised(points, z):
            return np.column_stack([points, np.broadcast_to(z, len(points))])

        n = len(b.corners)
        wall = "RoofMetal" if b.roof_material == "RoofMetal" else "Wall"
        for i in range(n):
            p, q = b.corners[i], b.corners[(i + 1) % n]
            side = np.append(q - p, 0.0)
            length = float(np.linalg.norm(side))
            faces[wall].add([[*p, low], [*q, low], [*q, eaves], [*p, eaves]], side, b.tint)
            if wall == "Wall":  # windows, just outside the wall
                out = np.cross(side / length, up) * 0.03
                for k in range(int(length // 3.0)):
                    for floor in range(int(b.height_m // 3.0)):
                        middle = np.array([*p, eaves - 1.6 - 3.0 * floor]) + side * (k + 0.5) / int(length // 3.0) + out
                        across, tall = side / length * 0.55, up * 0.65
                        faces["Wall"].add([middle - across - tall, middle + across - tall, middle + across + tall, middle - across + tall],
                                          side, _WINDOW_TINT)

        roof = faces[b.roof_material]
        if b.roof == "flat":
            _flat_roof(roof, raised(b.corners, eaves), b.tint)
            continue
        corners = b.corners if np.linalg.norm(b.corners[1] - b.corners[0]) >= np.linalg.norm(b.corners[2] - b.corners[1]) else np.roll(b.corners, -1, axis=0)
        long, short = _unit(corners[1] - corners[0]), _unit(corners[3] - corners[0])
        half_long, half_short = (np.linalg.norm(corners[k] - corners[0]) / 2 for k in (1, 3))
        middle = corners.mean(axis=0)
        reach_long, reach_short = half_long + OVERHANG_M, half_short + OVERHANG_M
        edge, top = eaves - _ROOF_PITCH * OVERHANG_M, eaves + _ROOF_PITCH * half_short
        ridge = max(reach_long - reach_short, 0.0) if b.roof == "hip" else reach_long

        def at(u, v, z):
            return np.array([*(middle + u * long + v * short), z])

        south_west, south_east, north_east, north_west = (at(u * reach_long, v * reach_short, edge) for u, v in ((-1, -1), (1, -1), (1, 1), (-1, 1)))
        west, east = at(-ridge, 0, top), at(ridge, 0, top)
        along = np.append(long, 0.0)
        roof.add([south_west, south_east, east, west] if ridge else [south_west, south_east, east], along, b.tint)
        roof.add([north_east, north_west, west, east] if ridge else [north_east, north_west, west], -along, b.tint)
        if b.roof == "hip":
            sideways = np.append(short, 0.0)
            roof.add([south_east, north_east, east], sideways, b.tint)
            roof.add([north_west, south_west, west], -sideways, b.tint)
        else:
            for sign in (1, -1):
                foot = [at(sign * half_long, -sign * half_short, eaves), at(sign * half_long, sign * half_short, eaves), at(sign * half_long, 0, top)]
                faces[wall].add(foot, foot[1] - foot[0], b.tint)
    return [merge(f.parts) for f in faces.values() if f.parts]


def _flat_roof(roof: _Faces, corners: np.ndarray, tint: float) -> None:
    """Any simple outline, cut into triangles one ear at a time."""
    left = list(range(len(corners)))

    def area(a, b, c):
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])

    while len(left) > 2:
        for i in range(len(left)):
            a, b, c = (corners[left[(i + k) % len(left)]] for k in (-1, 0, 1))
            others = (corners[j] for j in left if j not in (left[i - 1], left[i], left[(i + 1) % len(left)]))
            if area(a, b, c) > 0 and not any(min(area(a, b, p), area(b, c, p), area(c, a, p)) >= 0 for p in others):
                roof.add([a, b, c], [1.0, 0, 0], tint)
                del left[i]
                break
        else:
            return  # an outline that crosses itself


# --- Fire and smoke ---------------------------------------------------------

@dataclass(frozen=True)
class FlameCard:
    """One upright flame picture, turned towards the camera by its material. Metres."""

    x: float
    y: float
    width: float
    bottom: float
    height: float
    phase: float  # where in its loop it starts, 0 to 1
    variant: int  # which of the flames in flame.png
    mirrored: bool


@dataclass(frozen=True)
class FlameModel:
    """Flames of one typical height, filling a square or standing in a line."""

    height_m: float
    in_line: bool = False

    @property
    def name(self) -> str:
        return f"SM_LustraFlame{'Line' if self.in_line else ''}{self.height_m * 100:.0f}cm"

    @property
    def cards(self) -> List[FlameCard]:
        """The pictures it is made of. lustra.sim.fire_mask uses the same list."""
        return _line_cards(self.height_m) if self.in_line else _block_cards(self.height_m)


FLAME_MODELS = (*(FlameModel(h) for h in FLAME_HEIGHTS_M), *(FlameModel(h, in_line=True) for h in FLAME_LINE_HEIGHTS_M))


def flame_model(block: FlameBlock) -> Tuple[FlameModel, float, float]:
    """The model for a block, and how much to stretch it along its x axis and upwards."""
    in_line = block.line_m is not None
    model = min((m for m in FLAME_MODELS if m.in_line == in_line), key=lambda m: abs(np.log(m.height_m / block.height_m)))
    return model, block.line_m / FLAME_LINE_M if in_line else 1.0, block.height_m / model.height_m


@lru_cache(maxsize=None)
def _line_cards(model_height_m: float) -> List[FlameCard]:
    """Overlapping flames along the x axis, and lower ones behind them (-y) where the grass burns out."""
    rng = np.random.default_rng(1000 + int(model_height_m * 10))
    cards = []
    for spacing, back, tall in ((0.6, 0.0, 1.0), (0.9, 0.9, 0.55)):
        count = int(round(FLAME_LINE_M / spacing))
        for k in range(count):
            height = model_height_m / 0.85 * tall * float(rng.uniform(0.7, 1.15))
            cards.append(FlameCard(
                (k + 0.5 + float(rng.uniform(-0.3, 0.3))) * FLAME_LINE_M / count - FLAME_LINE_M / 2,
                -back + float(rng.uniform(-0.25, 0.25)), height * float(rng.uniform(0.9, 1.3)), -0.05 * height, height,
                float(rng.random()), int(rng.integers(FLAME_VARIANTS)), bool(rng.random() < 0.5)))
    return cards


@lru_cache(maxsize=None)
def _block_cards(model_height_m: float) -> List[FlameCard]:
    rng = np.random.default_rng(int(model_height_m * 10))
    # Flames fill about 85 % of their picture, which is twice as high as it is wide.
    # Low flames in grass and scrub form a wider, more ragged front.
    typical_height = model_height_m / 0.85
    typical_width = typical_height / 2 * float(np.interp(model_height_m, [2.0, 8.0], [2.0, 1.2]))
    crowding = float(np.interp(model_height_m, [4.0, 10.0], [3.0, 1.8]))
    count = int(np.clip(np.ceil(crowding * (FLAME_BLOCK_M / typical_width) ** 2), 2, 14))
    cards = []
    for k in range(count):
        # A sequence that fills a square evenly without lining up in rows (R2, Roberts 2018).
        x, y = ((0.5 + (k + 1) * step + rng.uniform(-0.06, 0.06)) % 1 - 0.5 for step in (0.7549, 0.5698))
        height = typical_height * float(rng.uniform(0.6, 1.2))
        cards.append(FlameCard(float(x) * FLAME_BLOCK_M, float(y) * FLAME_BLOCK_M, typical_width * float(rng.uniform(0.75, 1.2)),
                               -0.03 * height, height, float(rng.random()), k % FLAME_VARIANTS, bool(rng.random() < 0.5)))
    return cards


def flame_frames_per_s(model_height_m: float) -> float:
    """Large flames move more slowly."""
    return float(np.clip(24 * np.sqrt(4.0 / model_height_m), 9, 30))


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


def flames(model: FlameModel) -> List[Mesh]:
    cards = model.cards
    frames_per_s = flame_frames_per_s(model.height_m)
    mesh = _pictures([(c.x, c.y, 0) for c in cards], [c.width for c in cards], [c.height for c in cards],
                     [c.bottom for c in cards], np.array([(c.phase, c.variant + frames_per_s / 100) for c in cards]), "Flame")
    mirrored = np.repeat([c.mirrored for c in cards], 4)
    mesh.uvs[0][mirrored, 0] = 1 - mesh.uvs[0][mirrored, 0]
    return [mesh]


def smoke_puffs() -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Start (east, north, up), start of the loop (0 to 1) and picture (0 to 15) of a block's puffs."""
    rng = np.random.default_rng(9)
    n = 14
    reach = SMOKE_BLOCK_M * 0.35
    centers = np.column_stack([rng.uniform(-reach, reach, n), rng.uniform(-reach, reach, n), np.zeros(n)])
    phases = (np.arange(n) + rng.uniform(0, 0.6, n)) / n
    return centers, phases, np.floor(rng.random(n) * 15.99).astype(int)


def smoke() -> List[Mesh]:
    """Puffs that its material sends up and downwind (east) in a loop."""
    centers, phases, pictures = smoke_puffs()
    n = len(centers)
    return [_pictures(centers, np.ones(n), np.ones(n), np.full(n, -0.5), np.column_stack([phases, (pictures + 0.5) / 15.99]), "Smoke")]


# --- Clock ------------------------------------------------------------------

def clock(cells: int) -> List[Mesh]:
    """One small square per cell, which the material moves in front of the camera (see lustra.sim.clock)."""
    corners = np.array([[0, 0], [1, 0], [1, 1], [0, 1.0]])
    cell = np.repeat(np.arange(cells), 4)
    corner = np.tile(corners, (cells, 1))
    first = np.arange(cells)[:, None] * 4
    return [Mesh(
        "Clock", np.column_stack([np.zeros(len(cell)), corner * 0.01]), np.tile([1.0, 0, 0], (len(cell), 1)),
        [corner, corner, np.column_stack([cell, np.zeros(len(cell))])],
        np.concatenate([first + [0, 1, 2], first + [0, 2, 3]]),
    )]


# --- All of it --------------------------------------------------------------

def all_models(terrain: Terrain) -> Dict[str, List[Mesh]]:
    models: Dict[str, List[Mesh]] = {name: [tile] for name, tile in ground_tiles(terrain).items()}
    models["SM_LustraFarGround"] = [far_ground(terrain)]
    if terrain.settlement is not None:
        models["SM_LustraHouses"] = houses(terrain)
    for name in PLANTS:
        for level in range(3):
            models[f"SM_Lustra{name}_LOD{level}"] = plant(name, level)
    for name in SOLIDS:
        models[f"SM_Lustra{name}"] = solid(name)
    for model in FLAME_MODELS:
        models[model.name] = flames(model)
    models["SM_LustraSmoke"] = smoke()
    return models


# Material name -> texture files in izmir_map, for the materials that are a plain surface.
SURFACE_TEXTURES: Dict[str, Optional[str]] = {
    **{name: f"plants/{name}.png" for name in PLANTS if name != "GrassPatch"}, **{name: f"plants/{name}.jpg" for name in SOLIDS},
    "RoofTiles": "roof_tiles.jpg", "RoofMetal": "roof_metal.jpg", "RoofConcrete": "roof_concrete.jpg", "Wall": "wall.jpg",
    "PineBark": "pine_bark.jpg", "Flame": "flame.png", "Smoke": "smoke.png",
    "Clock": None,
    "Ground": None, "FarGround": None,
}
TEXTURE_DIR = DATA_DIR
