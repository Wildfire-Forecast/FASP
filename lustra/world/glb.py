"""Write models as .glb files, which Unreal imports in the right size and orientation."""

from __future__ import annotations

import json
import struct
from typing import Sequence

import numpy as np

from .models import Mesh

_ARRAY_BUFFER, _INDEX_BUFFER = 34962, 34963


def _to_gltf_axes(v: np.ndarray) -> np.ndarray:
    """Lustra's (east, north, up) to glTF's axes.

    Unreal imports glTF (x, y, z) as its own (x, z, y), and the plugin treats
    Unreal x as north and y as east, so glTF needs (north, up, east).
    """
    return v[:, [1, 2, 0]]


def build_glb(name: str, meshes: Sequence[Mesh]) -> bytes:
    binary = bytearray()
    gltf = {
        "asset": {"version": "2.0", "generator": "lustra"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0, "name": name}],
        "meshes": [{"name": name, "primitives": []}],
        "materials": [], "accessors": [], "bufferViews": [],
    }

    def add(data: np.ndarray, kind: str, component: int, target: int) -> int:
        binary.extend(b"\0" * (-len(binary) % 4))
        gltf["bufferViews"].append({"buffer": 0, "byteOffset": len(binary), "byteLength": data.nbytes, "target": target})
        binary.extend(data.tobytes())
        accessor = {"bufferView": len(gltf["bufferViews"]) - 1, "componentType": component, "count": len(data), "type": kind}
        if kind == "VEC3":
            accessor.update(min=data.min(axis=0).tolist(), max=data.max(axis=0).tolist())
        gltf["accessors"].append(accessor)
        return len(gltf["accessors"]) - 1

    for index, mesh in enumerate(meshes):
        gltf["materials"].append({"name": mesh.material, "doubleSided": True})
        attributes = {
            "POSITION": add(_to_gltf_axes(mesh.positions).astype("<f4"), "VEC3", 5126, _ARRAY_BUFFER),
            "NORMAL": add(_to_gltf_axes(mesh.normals).astype("<f4"), "VEC3", 5126, _ARRAY_BUFFER),
        }
        for i, uv in enumerate(mesh.uvs):
            # glTF measures v downwards. Only the first set is a place in a picture.
            data = np.column_stack([uv[:, 0], 1.0 - uv[:, 1]]) if i == 0 else uv
            attributes[f"TEXCOORD_{i}"] = add(data.astype("<f4"), "VEC2", 5126, _ARRAY_BUFFER)
        gltf["meshes"][0]["primitives"].append({
            "attributes": attributes, "material": index,
            "indices": add(mesh.triangles.astype("<u4").ravel(), "SCALAR", 5125, _INDEX_BUFFER),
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
