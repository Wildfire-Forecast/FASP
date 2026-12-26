"""Convert the assets_new models to .glb files Unreal can import with their textures.

The .obj files don't reference their textures, and Unreal guesses at an .obj's
units and up axis. glTF fixes both: metres, y up. Standard library only,
because Unreal's built-in Python runs this.
"""

from __future__ import annotations

import json
import os
import struct
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

from .layout import FLAME_ASSET, TILE_SIZE_M

Vec3 = Tuple[float, float, float]
# position, normal, texture coordinate
Vertex = Tuple[Vec3, Vec3, Tuple[float, float]]


@dataclass(frozen=True)
class Part:
    triangles: List[Vertex]  # three consecutive vertices per triangle
    texture_path: str
    tint: Vec3 = (1.0, 1.0, 1.0)  # linear RGB
    glows: bool = False


# asset name -> (.obj, texture) parts, relative to assets_new
_MODELS: Dict[str, List[Tuple[str, str]]] = {
    FLAME_ASSET: [("fire/fire.obj", "fire/fire.png")],
    "SM_LustraOak": [("oak/trunk.obj", "oak/trunk.png"), ("oak/leaves.obj", "oak/leaf_pattern.png")],
    "SM_LustraPine": [
        ("pinusbruita/trunk.obj", "pinusbruita/trunk.png"),
        ("pinusbruita/leaves.obj", "pinusbruita/leaf_pattern.png"),
    ],
    "SM_LustraDeadTree": [("tree/tree.obj", "tree/trunk.png")],
    "SM_LustraBush": [("bush/bush.obj", "bush/bush.png")],
    "SM_LustraSmallRock": [("smallrock/smallrock.obj", "smallrock/rock.png")],
    "SM_LustraMediumRock": [("mediumrock/mediumrock.obj", "mediumrock/rock.png")],
    "SM_LustraBigRock": [("bigrock/bigrock.obj", "bigrock/rock.png")],
}
_TILES = {
    "SM_LustraGrass": ("grass.png", (0.34, 0.49, 0.27)),
    "SM_LustraDirt": ("dirt.png", (0.45, 0.35, 0.23)),
}


def export_all(assets_dir: str, output_dir: str) -> Dict[str, str]:
    """Write one .glb per asset and return {asset name: path}."""
    os.makedirs(output_dir, exist_ok=True)
    paths = {}
    for name, parts in load_models(assets_dir).items():
        paths[name] = os.path.join(output_dir, f"{name}.glb")
        with open(paths[name], "wb") as f:
            f.write(build_glb(name, parts))
    return paths


def load_models(assets_dir: str) -> Dict[str, List[Part]]:
    models = {}
    for name, files in _MODELS.items():
        parts = [
            Part(read_obj(os.path.join(assets_dir, obj)), os.path.join(assets_dir, texture), glows=name == FLAME_ASSET)
            for obj, texture in files
        ]
        models[name] = _centered(parts)
    for name, (texture, srgb) in _TILES.items():
        tint = tuple(_srgb_to_linear(c) for c in srgb)
        models[name] = [Part(_tile(), os.path.join(assets_dir, texture), tint)]
    return models


def _centered(parts: Sequence[Part]) -> List[Part]:
    """Put the model's horizontal middle on its origin.

    Some models were exported off-centre. The flame sits 0.93 m to the side,
    which at scale 20 draws it 19 m from where it was placed.
    """
    points = [position for part in parts for position, _, _ in part.triangles]
    mid_x, mid_y = ((min(p[a] for p in points) + max(p[a] for p in points)) / 2.0 for a in (0, 1))
    return [
        Part(
            [((x - mid_x, y - mid_y, z), normal, uv) for (x, y, z), normal, uv in part.triangles],
            part.texture_path, part.tint, part.glows,
        )
        for part in parts
    ]


def _tile() -> List[Vertex]:
    h, up = TILE_SIZE_M / 2.0, (0.0, 0.0, 1.0)
    sw, se, ne, nw = (
        ((x, y, 0.0), up, (u, v)) for x, y, u, v in ((-h, -h, 0, 0), (h, -h, 1, 0), (h, h, 1, 1), (-h, h, 0, 1))
    )
    return [sw, se, ne, sw, ne, nw]


def read_obj(path: str) -> List[Vertex]:
    positions, normals, uvs, triangles = [], [], [], []
    with open(path, encoding="utf-8") as f:
        for line in f:
            kind, *values = line.split() or [""]
            if kind == "v":
                positions.append(tuple(float(v) for v in values[:3]))
            elif kind == "vn":
                normals.append(tuple(float(v) for v in values[:3]))
            elif kind == "vt":
                uvs.append(tuple(float(v) for v in values[:2]))
            elif kind == "f":
                corners = []
                for value in values:
                    v, vt, vn = (int(i) - 1 for i in value.split("/"))
                    corners.append((positions[v], normals[vn], uvs[vt]))
                for i in range(1, len(corners) - 1):
                    triangles += [corners[0], corners[i], corners[i + 1]]
    return triangles


def _to_gltf_axes(v: Vec3) -> Vec3:
    """Lustra's (east, north, up) to glTF's axes.

    Unreal imports glTF (x, y, z) as its own (x, z, y), and the plugin treats
    Unreal x as north and y as east, so glTF needs (north, up, east).
    """
    east, north, up = v
    return north, up, east


def build_glb(name: str, parts: Sequence[Part]) -> bytes:
    binary = bytearray()
    gltf = {
        "asset": {"version": "2.0", "generator": "lustra"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0, "name": name}],
        "meshes": [{"name": name, "primitives": []}],
        "materials": [], "textures": [], "images": [], "accessors": [], "bufferViews": [],
    }

    def add_view(data: bytes) -> int:
        binary.extend(b"\0" * (-len(binary) % 4))
        gltf["bufferViews"].append({"buffer": 0, "byteOffset": len(binary), "byteLength": len(data)})
        binary.extend(data)
        return len(gltf["bufferViews"]) - 1

    def add_accessor(rows: Sequence[Sequence[float]], kind: str) -> int:
        data = b"".join(struct.pack(f"<{len(row)}f", *row) for row in rows)
        accessor = {"bufferView": add_view(data), "componentType": 5126, "count": len(rows), "type": kind}
        if kind == "VEC3":
            accessor["min"] = [min(c) for c in zip(*rows)]
            accessor["max"] = [max(c) for c in zip(*rows)]
        gltf["accessors"].append(accessor)
        return len(gltf["accessors"]) - 1

    for index, part in enumerate(parts):
        with open(part.texture_path, "rb") as f:
            image = f.read()
        # Some of the .png files are really JPEGs.
        mime_type = "image/png" if image.startswith(b"\x89PNG") else "image/jpeg"
        gltf["images"].append({"bufferView": add_view(image), "mimeType": mime_type, "name": f"T_{name}_{index}"})
        gltf["textures"].append({"source": index})
        material = {
            "name": f"M_{name}_{index}",
            "doubleSided": True,
            "pbrMetallicRoughness": {
                "baseColorTexture": {"index": index},
                "baseColorFactor": [*part.tint, 1.0],
                "metallicFactor": 0.0,
                "roughnessFactor": 1.0,
            },
        }
        if part.glows:
            material["emissiveTexture"] = {"index": index}
            material["emissiveFactor"] = [1.0, 1.0, 1.0]
        gltf["materials"].append(material)
        gltf["meshes"][0]["primitives"].append({
            "attributes": {
                "POSITION": add_accessor([_to_gltf_axes(p) for p, _, _ in part.triangles], "VEC3"),
                "NORMAL": add_accessor([_to_gltf_axes(n) for _, n, _ in part.triangles], "VEC3"),
                # glTF measures v from the top of the image, .obj from the bottom.
                "TEXCOORD_0": add_accessor([(u, 1.0 - v) for _, _, (u, v) in part.triangles], "VEC2"),
            },
            "material": index,
        })

    binary.extend(b"\0" * (-len(binary) % 4))
    gltf["buffers"] = [{"byteLength": len(binary)}]
    header = json.dumps(gltf).encode("utf-8")
    header += b" " * (-len(header) % 4)
    total = 12 + 8 + len(header) + 8 + len(binary)
    return b"".join([
        struct.pack("<4sII", b"glTF", 2, total),
        struct.pack("<I4s", len(header), b"JSON"), header,
        struct.pack("<I4s", len(binary), b"BIN\0"), bytes(binary),
    ])


def _srgb_to_linear(c: float) -> float:
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4
