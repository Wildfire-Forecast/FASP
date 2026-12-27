"""Turn Poly Haven's scanned plants into models light enough to place a million times.

    python izmir_map/make_plant_models.py WORK_DIR [NAME ...]

Needs Blender's Python module (pip install bpy) and downloads about 900 MB into WORK_DIR.
The scans have up to two million triangles each. Every plant is split into clumps of
twigs, each clump is photographed from two sides, and the pictures are put on flat cards
where the clump was. Writes plants/NAME.npz (the cards, at three levels of detail) and
plants/NAME.png (their pictures), and the ground pictures.
"""

import json
import math
import os
import subprocess
import sys

import bpy
import cv2
import numpy as np
from mathutils import Matrix

HERE = os.path.dirname(os.path.abspath(__file__))
OUTPUT = os.path.join(HERE, "plants")

# name: (Poly Haven asset, object, clumps in the detailed and the middle level, atlas size, has a trunk)
PLANTS = {
    "PineTall0": ("pine_tree_01", "pine_tree_01_a_LOD2", (56, 16), 2048, True),
    "PineTall1": ("pine_tree_01", "pine_tree_01_b_LOD2", (56, 16), 2048, True),
    "PineTall2": ("pine_tree_01", "pine_tree_01_c_LOD2", (56, 16), 2048, True),
    "PineYoung0": ("pine_sapling_medium", "pine_sapling_medium_a_LOD2", (48, 14), 2048, True),
    "PineYoung1": ("pine_sapling_medium", "pine_sapling_medium_b_LOD2", (48, 14), 2048, True),
    "PineYoung2": ("pine_sapling_medium", "pine_sapling_medium_c_LOD2", (48, 14), 2048, True),
    "Shrub0": ("searsia_lucida", "searsia_lucida_a_LOD1", (14, 5), 1024, False),
    "Shrub1": ("searsia_lucida", "searsia_lucida_c_LOD1", (14, 5), 1024, False),
    "Shrub2": ("searsia_burchellii", "searsia_burchellii_medium_LOD1", (18, 6), 1024, False),
    "DryBush": ("wild_rooibos_bush", "wild_rooibos_bush_a", (8, 3), 1024, False),
    "GrassTuft": ("grass_medium_02", "grass_medium_02_e", (2, 1), 512, False),
}
# Turkish red pine and the shrubs around Izmir are a lighter green than the scanned kinds (blue, green, red).
LEAF_GAINS = {
    **{f"Pine{size}{i}": (1.05, 1.5, 1.35) for size in ("Tall", "Young") for i in range(3)},
    "Shrub0": (1.0, 1.15, 1.05), "Shrub1": (1.0, 1.15, 1.05), "Shrub2": (1.1, 1.4, 1.25), "DryBush": (1.5, 1.6, 1.6),
}
# name: (Poly Haven asset, object, triangles to keep)
SOLIDS = {
    "Rock": ("namaqualand_boulder_03", "namaqualand_boulder_03_LOD3", 700),
    "FallenTrunk": ("dead_tree_trunk_02", "dead_tree_trunk_02_LOD3", 900),
}
GROUND = {"ground_litter": "forrest_ground_03", "ground_grass": "grass_ground", "ground_soil": "dry_ground_rocks"}


def fetch(url, path):
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        subprocess.run(["curl", "-sfL", "--retry", "3", "-o", path + ".part", url], check=True)
        os.replace(path + ".part", path)


def files_of(asset):
    return json.loads(subprocess.run(["curl", "-sfL", "--retry", "3", f"https://api.polyhaven.com/files/{asset}"],
                                     check=True, capture_output=True).stdout)


def download_model(asset, work_dir):
    entry = files_of(asset)["blend"]["1k"]["blend"]
    path = os.path.join(work_dir, asset, f"{asset}.blend")
    fetch(entry["url"], path)
    for name, item in entry["include"].items():
        fetch(item["url"], os.path.join(work_dir, asset, name))
    return path


# --- Reading a scan ---------------------------------------------------------

def read_scan(path, object_name):
    """Triangles of one plant: corners (n, 3, 3), picture coordinates (n, 3, 2), material index, and the materials' pictures."""
    bpy.ops.wm.open_mainfile(filepath=path)
    source = bpy.data.objects[object_name]
    mesh = source.data
    mesh.calc_loop_triangles()
    n = len(mesh.loop_triangles)
    vertices, loops, material = np.empty(n * 3, np.int32), np.empty(n * 3, np.int32), np.empty(n, np.int32)
    mesh.loop_triangles.foreach_get("vertices", vertices)
    mesh.loop_triangles.foreach_get("loops", loops)
    mesh.loop_triangles.foreach_get("material_index", material)
    points = np.empty(len(mesh.vertices) * 3, np.float32)
    mesh.vertices.foreach_get("co", points)
    turn = np.array(source.matrix_world.to_3x3(), np.float32)
    points = points.reshape(-1, 3) @ turn.T
    if mesh.uv_layers.active:
        uv = np.empty(len(mesh.loops) * 2, np.float32)
        mesh.uv_layers.active.data.foreach_get("uv", uv)
        uv = uv.reshape(-1, 2)
    else:  # the smaller pines keep them as plain vectors
        uv = np.empty(len(mesh.loops) * 3, np.float32)
        mesh.attributes["UVMap"].data.foreach_get("vector", uv)
        uv = uv.reshape(-1, 3)[:, :2]

    pictures = []
    for m in mesh.materials:
        images = [node.image for node in m.node_tree.nodes if node.type == "TEX_IMAGE" and node.image] if m else []

        def named(*parts):
            return next((bpy.path.abspath(i.filepath) for part in parts for i in images if part in i.filepath), None)

        trunk = "_" + object_name.split("_")[3] + "_diff_" if m and "_trunk_" in m.name else "_diff_"
        pictures.append((named("_dry_diff_", trunk, "_diff_"), named("_alpha_"), m.name if m else ""))
    return points[vertices].reshape(n, 3, 3), uv[loops].reshape(n, 3, 2), material, pictures


def clumps(centers, count, rng):
    """Which clump each triangle belongs to (k-means on a sample)."""
    sample = centers[rng.choice(len(centers), min(20000, len(centers)), replace=False)].astype(np.float32)
    cv2.setRNGSeed(1)
    _, _, middles = cv2.kmeans(sample, count, None, (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 60, 1e-3), 3,
                               cv2.KMEANS_PP_CENTERS)
    label = np.empty(len(centers), np.int32)
    for start in range(0, len(centers), 50000):
        part = centers[start:start + 50000]
        label[start:start + 50000] = np.argmin(((part[:, None] - middles[None]) ** 2).sum(-1), axis=1)
    return label


# --- Photographing ----------------------------------------------------------

class Studio:
    """Renders sets of triangles as they look in even light, on a transparent background."""

    def __init__(self, pictures):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        self.scene = scene = bpy.context.scene
        world = bpy.data.worlds.new("Even light")
        world.color = (1, 1, 1)
        world.use_nodes = True
        world.node_tree.nodes["Background"].inputs[0].default_value = (1, 1, 1, 1)
        scene.world = world
        self.camera = bpy.data.objects.new("Camera", bpy.data.cameras.new("Camera"))
        self.camera.data.type = "ORTHO"
        self.camera.data.clip_end = 1000
        scene.collection.objects.link(self.camera)
        scene.camera = self.camera
        scene.render.engine = "CYCLES"
        scene.cycles.samples = 24
        scene.cycles.use_denoising = False
        scene.cycles.max_bounces = 1
        scene.cycles.transparent_max_bounces = 64
        scene.render.film_transparent = True
        scene.render.image_settings.file_format = "PNG"
        scene.render.image_settings.color_mode = "RGBA"
        scene.view_settings.view_transform = "Standard"
        self.materials = [self._material(*p) for p in pictures]

    @staticmethod
    def _material(colour, alpha, name):
        material = bpy.data.materials.new(name or "Unused")
        if not colour:
            return material
        material.use_nodes = True
        nodes, link = material.node_tree.nodes, material.node_tree.links.new
        nodes.clear()

        def picture(path, space):
            node = nodes.new("ShaderNodeTexImage")
            node.image = bpy.data.images.load(path)
            node.image.colorspace_settings.name = space
            return node.outputs[0]

        def mix(share, a, b):
            node = nodes.new("ShaderNodeMixShader")
            if isinstance(share, float):
                node.inputs[0].default_value = share
            else:
                link(share, node.inputs[0])
            link(a, node.inputs[1])
            link(b, node.inputs[2])
            return node.outputs[0]

        # Half evenly lit and half plain colour: Unreal adds its own light and shadow on top.
        source = picture(colour, "sRGB")
        plain, lit = nodes.new("ShaderNodeEmission"), nodes.new("ShaderNodeBsdfDiffuse")
        link(source, plain.inputs[0])
        link(source, lit.inputs[0])
        surface = mix(0.5, plain.outputs[0], lit.outputs[0])
        if alpha:
            surface = mix(picture(alpha, "Non-Color"), nodes.new("ShaderNodeBsdfTransparent").outputs[0], surface)
        link(surface, nodes.new("ShaderNodeOutputMaterial").inputs[0])
        return material

    def photograph(self, corners, uvs, material, middle, right, up, size, pixels, path):
        mesh = bpy.data.meshes.new("Clump")
        n = len(corners)
        mesh.vertices.add(n * 3)
        mesh.vertices.foreach_set("co", corners.astype(np.float32).ravel())
        mesh.loops.add(n * 3)
        mesh.loops.foreach_set("vertex_index", np.arange(n * 3, dtype=np.int32))
        mesh.polygons.add(n)
        mesh.polygons.foreach_set("loop_start", np.arange(0, n * 3, 3, dtype=np.int32))
        for m in self.materials:
            mesh.materials.append(m)
        mesh.polygons.foreach_set("material_index", material)
        mesh.uv_layers.new().data.foreach_set("uv", uvs.astype(np.float32).ravel())
        mesh.update(calc_edges=True)
        clump = bpy.data.objects.new("Clump", mesh)
        self.scene.collection.objects.link(clump)

        back = np.cross(right, up)
        place = Matrix(np.vstack([np.column_stack([right, up, back, middle + back * 100]), [0, 0, 0, 1]]).tolist())
        self.camera.matrix_world = place
        self.camera.data.ortho_scale = size
        self.scene.render.resolution_x = self.scene.render.resolution_y = pixels
        self.scene.render.filepath = path
        bpy.ops.render.render(write_still=True)
        bpy.data.objects.remove(clump)
        bpy.data.meshes.remove(mesh)
        return cv2.imread(path, cv2.IMREAD_UNCHANGED)


def unit(v):
    return v / max(np.linalg.norm(v), 1e-9)


def views(points, whole):
    """Directions to photograph a clump from, each as the picture's (right, up)."""
    if whole:  # the whole plant: three sides and the top
        sides = [(np.array([math.cos(a), math.sin(a), 0.0]), np.array([0, 0, 1.0])) for a in (0, math.pi / 3, 2 * math.pi / 3)]
        return sides + [(np.array([1.0, 0, 0]), np.array([0, 1.0, 0]))]
    _, axes = np.linalg.eigh(np.cov(points.T))
    long, middle, thin = axes[:, 2], axes[:, 1], axes[:, 0]
    return [(middle, long), (thin, long)]


# --- One plant --------------------------------------------------------------

def trunk_line(corners, is_bark):
    """Middle and radius of the trunk every 1.2 m, found by following the bark up from the ground."""
    points = corners[is_bark].reshape(-1, 3)
    top = points[:, 2].max()
    low = points[points[:, 2] < 0.4]
    middle, radius = np.median(low[:, :2], axis=0), 0.35
    rows = []
    for z in np.arange(0.2, top * 0.9, 1.2):
        near = points[(np.abs(points[:, 2] - z) < 0.25)]
        near = near[np.hypot(*(near[:, :2] - middle).T) < max(1.5 * radius, 0.12)]
        if len(near) > 8:
            middle = near[:, :2].mean(axis=0)
            radius = min(radius, float(np.median(np.hypot(*(near[:, :2] - middle).T))))
        rows.append((*middle, z, radius))
    return np.array(rows, np.float32)


def freshen(atlas, gains):
    """Recolour the leaves, but not the twigs. Leaves have more green than their red and blue suggest."""
    blue, green, red = (atlas[..., k].astype(np.float32) for k in range(3))
    leafiness = np.clip((2 * green - red - blue) / (green + 1) / 0.2, 0, 1)[..., None]
    colour = atlas[..., :3] * (1 + leafiness * (np.array(gains, np.float32) - 1))
    atlas[..., :3] = colour.clip(0, 255).astype(np.uint8)


def make(name, work_dir):
    asset, object_name, counts, atlas_size, has_trunk = PLANTS[name]
    corners, uvs, material, pictures = read_scan(download_model(asset, work_dir), object_name)
    corners = corners - [*np.median(corners[corners[:, :, 2].min(axis=1) < corners[..., 2].min() + 0.15].reshape(-1, 3)[:, :2], axis=0), 0]
    rng = np.random.default_rng(1)
    result = {"height_m": np.float32(np.percentile(corners[..., 2], 99.95))}
    leafy = np.ones(len(corners), bool)
    centers = corners.mean(axis=1)
    if has_trunk:
        is_bark = np.array(["twig" not in p[2] and "dead" not in p[2] for p in pictures])[material]
        line = trunk_line(corners, is_bark)
        result["trunk"] = line
        at = np.array([np.interp(centers[:, 2], line[:, 2], line[:, k]) for k in (0, 1, 3)])
        leafy = ~(is_bark & (np.hypot(centers[:, 0] - at[0], centers[:, 1] - at[1]) < 2.2 * at[2] + 0.05))

    studio = Studio(pictures)
    pictures_needed = 2 * sum(counts) + 4
    per_side = math.ceil(math.sqrt(pictures_needed))
    pixels = atlas_size // per_side
    atlas = np.zeros((atlas_size, atlas_size, 4), np.uint8)
    cell = 0
    for level, count in enumerate((*counts, 1)):
        whole = level == 2
        chosen = np.ones(len(corners), bool) if whole else leafy
        index = np.flatnonzero(chosen)
        label = np.zeros(len(index), np.int32) if count == 1 else clumps(centers[index], count, rng)
        cards, places = [], []
        for k in range(count):
            mine = index[label == k]
            if len(mine) < 3:
                continue
            points = corners[mine].reshape(-1, 3)
            for right, up in views(points, whole or count == 1):
                a, b = points @ right, points @ up
                back = unit(np.cross(right, up))
                depth = float(np.median(points @ back)) if abs(back[2]) < 0.99 or not whole else float(np.percentile(points[:, 2], 70))
                middle = right * (a.min() + a.max()) / 2 + up * (b.min() + b.max()) / 2 + back * depth
                half_a, half_b = (np.ptp(a) / 2, np.ptp(b) / 2)
                size = 2 * max(half_a, half_b) * pixels / (pixels - 4)
                image = studio.photograph(corners[mine], uvs[mine], material[mine], middle, right, unit(up), size, pixels,
                                          os.path.join(work_dir, "cell.png"))
                row, column = divmod(cell, per_side)
                atlas[row * pixels:(row + 1) * pixels, column * pixels:(column + 1) * pixels] = image
                cell += 1
                signs = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]], float)
                cards.append(middle + signs[:, :1] * half_a * right + signs[:, 1:] * half_b * up)
                spot = np.array([column + 0.5, row + 0.5]) + signs * [1, -1] * np.array([half_a, half_b]) / size
                places.append([0, 1] + [1, -1] * spot * pixels / atlas_size)
        result[f"cards{level}"] = np.array(cards, np.float32)
        result[f"uvs{level}"] = np.array(places, np.float32)
        print(f"{name} level {level}: {len(cards)} cards", flush=True)
    os.makedirs(OUTPUT, exist_ok=True)
    np.savez_compressed(os.path.join(OUTPUT, f"{name}.npz"), **result)
    if name in LEAF_GAINS:
        freshen(atlas, LEAF_GAINS[name])
    cv2.imwrite(os.path.join(OUTPUT, f"{name}.png"), spread_colour(atlas), [cv2.IMWRITE_PNG_COMPRESSION, 9])


def spread_colour(image):
    """Fill the see-through parts with the colour around them, so the edges don't turn dark when seen from afar."""
    colour, alpha = image[..., :3].astype(np.float32), image[..., 3].astype(np.float32) / 255
    solid = (alpha > 0.5).astype(np.float32)
    filled, weight = colour * solid[..., None], solid
    for sigma in (1.5, 4, 12, 40):
        near = cv2.GaussianBlur(filled, (0, 0), sigma)
        share = cv2.GaussianBlur(weight, (0, 0), sigma)
        empty = (weight < 0.5) & (share > 0.02)
        filled[empty] = near[empty] / share[empty][:, None]
        weight = np.where(empty, 1.0, weight).astype(np.float32)
    # Nobody sees these pixels, and coarse steps keep the file small.
    hidden = image[..., 3] == 0
    filled[hidden] = np.round(filled[hidden] / 16) * 16
    return np.dstack([filled.clip(0, 255).astype(np.uint8), image[..., 3]])


def make_solid(name, work_dir):
    """A rock or a log: the scan itself with fewer triangles."""
    asset, object_name, keep = SOLIDS[name]
    bpy.ops.wm.open_mainfile(filepath=download_model(asset, work_dir))
    source = bpy.data.objects[object_name]
    simpler = source.modifiers.new("Simpler", "DECIMATE")
    simpler.ratio = keep / len(source.data.polygons)
    simpler.use_collapse_triangulate = True
    mesh = source.evaluated_get(bpy.context.evaluated_depsgraph_get()).to_mesh()
    mesh.calc_loop_triangles()
    matrix = np.array(source.matrix_world)
    loops = np.array([t.loops[:] for t in mesh.loop_triangles])
    corner_vertex = np.array([loop.vertex_index for loop in mesh.loops])
    points = np.array([v.co[:] for v in mesh.vertices]) @ matrix[:3, :3].T
    normals = np.array([v.normal[:] for v in mesh.vertices]) @ matrix[:3, :3].T
    uvs = np.array([d.uv[:] for d in mesh.uv_layers.active.data])
    points -= [*(points[:, :2].min(axis=0) + points[:, :2].max(axis=0)) / 2, points[:, 2].min()]
    os.makedirs(OUTPUT, exist_ok=True)
    np.savez_compressed(os.path.join(OUTPUT, f"{name}.npz"), positions=points[corner_vertex].astype(np.float32),
                        normals=normals[corner_vertex].astype(np.float32), uvs=uvs.astype(np.float32),
                        triangles=loops.astype(np.int32))
    entry = files_of(asset)["Diffuse"]["1k"]["jpg"]
    path = os.path.join(work_dir, asset, "Diffuse.jpg")
    fetch(entry["url"], path)
    cv2.imwrite(os.path.join(OUTPUT, f"{name}.jpg"), cv2.imread(path), [cv2.IMWRITE_JPEG_QUALITY, 88])


def make_ground(work_dir):
    for name, asset in GROUND.items():
        entry = files_of(asset)["Diffuse"]["2k"]["jpg"]
        path = os.path.join(work_dir, asset, "Diffuse.jpg")
        fetch(entry["url"], path)
        image = cv2.imread(path)
        if name == "ground_grass":  # by August the grass around Izmir is straw-coloured
            grey = image.mean(axis=2, keepdims=True)
            image = (grey * [0.95, 1.36, 1.62] * 0.8 + image * 0.25).clip(0, 255).astype(np.uint8)
        if name == "ground_litter":  # fallen pine needles are browner than this scan's soil
            image = (image * [0.68, 0.70, 0.72]).astype(np.uint8)
        cv2.imwrite(os.path.join(HERE, f"{name}.jpg"), image, [cv2.IMWRITE_JPEG_QUALITY, 88])
    bark = os.path.join(os.path.dirname(download_model("pine_tree_01", work_dir)), "textures", "pine_tree_01_bark_diff_1k.png")
    cv2.imwrite(os.path.join(HERE, "pine_bark.jpg"), cv2.imread(bark), [cv2.IMWRITE_JPEG_QUALITY, 88])


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    for wanted in sys.argv[2:] or (*PLANTS, *SOLIDS):
        (make if wanted in PLANTS else make_solid)(wanted, sys.argv[1])
    if len(sys.argv) == 2:
        make_ground(sys.argv[1])
