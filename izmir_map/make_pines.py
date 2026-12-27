"""Draw pines that look like Turkish red pine (Pinus brutia) from the air.

    python izmir_map/make_pines.py WORK_DIR

Needs Blender's Python module (pip install bpy). The needles of Poly Haven's scanned
pines blur into leafy clumps on models this light. So here a few branches with tufts of
long needles are modelled one needle at a time and photographed from above and from the
side. Each tree then carries those pictures on flat cards that radiate from its trunk,
which is what one sees of a pine from a drone. Writes plants/Pine*.npz and plants/Pine*.png
in the same form as make_plant_models.py.
"""

import math
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from make_plant_models import OUTPUT, Studio, spread_colour, unit  # noqa: E402

ATLAS, PER_SIDE = 2048, 4
CELL = ATLAS // PER_SIDE
BRANCH_KINDS = 3
BRANCH_M = 2.4
NEEDLE_M = 0.13
# Colours of the parts (red, green, blue): needles from inside to tip, dead needles, bark.
PALETTE = [(72, 83, 45), (88, 100, 52), (105, 116, 60), (127, 134, 72), (138, 104, 64), (92, 72, 58)]
DEAD, BARK = 4, 5


def turned(direction, angle, around):
    """``direction`` turned by an angle around a unit axis (Rodrigues)."""
    return (direction * math.cos(angle) + np.cross(around, direction) * math.sin(angle)
            + around * (around @ direction) * (1 - math.cos(angle)))


class Parts:
    """Triangles, each with one colour of the palette."""

    def __init__(self):
        self.triangles, self.colours = [], []

    def stick(self, start, end, radius_start, radius_end):
        axis = unit(end - start)
        side = unit(np.cross(axis, [0.3, 0.2, 1.0]))
        other = np.cross(axis, side)
        ring = [side * math.cos(a) + other * math.sin(a) for a in np.linspace(0, 2 * math.pi, 6)[:-1]]
        for i in range(5):
            a, b = ring[i], ring[(i + 1) % 5]
            p, q, r, s = start + a * radius_start, start + b * radius_start, end + b * radius_end, end + a * radius_end
            self.triangles += [(p, q, r), (p, r, s)]
            self.colours += [BARK, BARK]

    def tuft(self, tip, direction, needles, colour, rng):
        side = unit(np.cross(direction, [0.1, 0.3, 1.0]))
        for _ in range(needles):
            out = turned(turned(direction, rng.uniform(0.15, 1.25), side), rng.uniform(0, 2 * math.pi), direction)
            base = tip - direction * rng.uniform(0, 0.07)
            across = unit(np.cross(out, rng.normal(size=3))) * 0.0028
            self.triangles.append((base - across, base + across, base + out * NEEDLE_M * rng.uniform(0.7, 1.1)))
            self.colours.append(DEAD if rng.random() < 0.02 else int(np.clip(colour + rng.integers(-1, 2), 0, 3)))

    def arrays(self):
        n = len(self.colours)
        uv = np.repeat(np.array([[(c + 0.5) / len(PALETTE), 0.5] for c in self.colours], np.float32)[:, None], 3, axis=1)
        return np.array(self.triangles, np.float32), uv, np.zeros(n, np.int32)


def branch(seed):
    """A branch along x with side shoots left and right, growing slightly upwards. The outer part carries the needles."""
    rng = np.random.default_rng(seed)
    parts = Parts()

    def shoot(start, direction, length, radius, depth):
        steps = max(int(length / 0.12), 2)
        point, points = start, [start]
        for _ in range(steps):
            direction = unit(direction + rng.normal(0, 0.05, 3) * [1, 1, 0.6] + [0, 0, 0.03])
            point = point + direction * length / steps
            points.append(point)
        for i in range(steps):
            r = [radius * (1 - 0.8 * (i + k) / steps) + 0.002 for k in (0, 1)]
            parts.stick(points[i], points[i + 1], *r)
            along = (i + 1) / steps
            if depth > 0 and 0.22 < along < 0.97:
                for side in (-1, 1):
                    if rng.random() < 0.85:
                        away = turned(direction, side * rng.uniform(0.6, 1.0), np.array([0, 0, 1.0]))
                        away = unit(away + [0, 0, rng.uniform(-0.05, 0.3)])
                        reach = length * (0.52 if depth == 2 else 0.45) * (1.08 - along) + 0.10
                        shoot(points[i + 1], away, reach * rng.uniform(0.7, 1.2), radius * 0.45, depth - 1)
            # Red pine keeps its needles near the ends of the shoots, so its branches look tufted.
            if along > (0.8 if depth == 2 else 0.45):
                parts.tuft(points[i + 1], direction, 34, 1 + round(2 * along) if depth < 2 else 3, rng)
        parts.tuft(point, direction, 60, 3, rng)

    shoot(np.zeros(3), np.array([1.0, 0, 0]), BRANCH_M, 0.022, 2)
    return parts.arrays()


def tree(kind, seed):
    """Height, trunk line and branches (start, direction, length, picture) of one tree."""
    rng = np.random.default_rng(100 + seed)
    tall = kind == "Tall"
    height = 11.0 if tall else 5.5
    base = height * (rng.uniform(0.28, 0.38) if tall else 0.06)
    widest = height * (0.27 if tall else 0.30)
    lean = rng.normal(0, 0.03, 2)
    z = np.linspace(0, height * 0.97, 10)
    trunk = np.column_stack([lean[0] * z + 0.10 * np.sin(z * 0.7 + seed), lean[1] * z + 0.10 * np.cos(z * 0.6) - 0.10, z,
                             (0.15 if tall else 0.07) * (1 - 0.88 * z / z[-1])])
    count = 54 if tall else 40
    branches = []
    lopsided = rng.uniform(0, 2 * math.pi)
    for k in range(count):
        t = ((k + rng.uniform(0, 1)) / count) ** 0.9
        up = base + t * (height * 0.96 - base)
        azimuth = 2.39996 * k + rng.uniform(-0.35, 0.35)
        if tall:  # a rounded, uneven crown
            reach = widest * (0.45 + 0.55 * math.sin(math.pi * min(0.18 + 0.75 * t, 1.0))) * (1.0 if t < 0.75 else 1.35 - 0.95 * (t - 0.4))
            rise = 0.12 + 0.85 * t ** 1.5
        else:  # still a cone
            reach, rise = widest * (1 - t) ** 0.75 + 0.18 * widest, 0.30 + 0.7 * t
        reach *= rng.uniform(0.72, 1.2) * (1 + 0.15 * math.cos(azimuth - lopsided))
        start = np.array([*(np.interp(up, trunk[:, 2], trunk[:, i]) for i in (0, 1)), up])
        direction = np.array([math.cos(azimuth) * math.cos(rise), math.sin(azimuth) * math.cos(rise), math.sin(rise)])
        branches.append((start, direction, reach, int(rng.integers(BRANCH_KINDS))))
    top = trunk[-1, :3]
    for a in (0.0, 2.1, 4.2):  # the leader
        branches.append((top - [0, 0, 0.25 * widest], unit(np.array([0.35 * math.cos(a), 0.35 * math.sin(a), 1.0])), 0.55 * widest, 0))
    return height, trunk.astype(np.float32), branches


SIGNS = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]], float)


def cell_uvs(cell, half_a, half_b, size):
    row, column = divmod(cell, PER_SIDE)
    spot = np.array([column + 0.5, row + 0.5]) + SIGNS * [1, -1] * np.array([half_a, half_b]) / size
    return np.array([0, 1]) + [1, -1] * spot / PER_SIDE


def cards_for(branches, frames, every, wider):
    """Two cards for each branch: one lying flat like the branch, and one upright through it."""
    cards, uvs = [], []
    for start, direction, length, kind in branches[::every] + ([] if every == 1 else branches[-1:]):
        level = unit(np.cross([0, 0, 1.0], direction))
        above = np.cross(direction, level)
        for view, across in ((0, level), (1, above)):
            middle_a, middle_b, half_a, half_b, size, cell = frames[kind, view]
            s = length / BRANCH_M
            middle = start + direction * middle_a * s + across * middle_b * s * wider
            cards.append(middle + SIGNS[:, :1] * half_a * s * direction + SIGNS[:, 1:] * half_b * s * wider * across)
            uvs.append(cell_uvs(cell, half_a, half_b, size))
    return np.array(cards), np.array(uvs)


def tube(trunk):
    ring = np.linspace(0, 2 * math.pi, 7)[:-1]
    rings = [np.column_stack([x + r * np.cos(ring), y + r * np.sin(ring), np.full(6, z)]) for x, y, z, r in trunk]
    out = []
    for a, b in zip(rings, rings[1:]):
        for i in range(6):
            j = (i + 1) % 6
            out += [(a[i], a[j], b[j]), (a[i], b[j], b[i])]
    return np.array(out, np.float32)


def photograph(studio, corners, uvs, material, right, up, work_dir):
    points = corners.reshape(-1, 3)
    a, b = points @ right, points @ up
    half_a, half_b = np.ptp(a) / 2, np.ptp(b) / 2
    size = 2 * max(half_a, half_b) * CELL / (CELL - 8)
    middle_a, middle_b = (a.min() + a.max()) / 2, (b.min() + b.max()) / 2
    image = studio.photograph(corners, uvs, material, right * middle_a + up * middle_b, right, up, size, CELL, os.path.join(work_dir, "cell.png"))
    return image, (middle_a, middle_b, half_a, half_b, size)


def main(work_dir):
    os.makedirs(work_dir, exist_ok=True)
    palette = os.path.join(work_dir, "palette.png")
    cv2.imwrite(palette, np.kron(np.array(PALETTE, np.uint8)[None, :, ::-1], np.ones((16, 16, 1), np.uint8)))
    studio = Studio([(palette, None, "Pine")])
    atlas = np.zeros((ATLAS, ATLAS, 4), np.uint8)

    def put(cell, image):
        row, column = divmod(cell, PER_SIDE)
        atlas[row * CELL:(row + 1) * CELL, column * CELL:(column + 1) * CELL] = image

    x, y, z = np.eye(3)
    frames = {}
    for kind in range(BRANCH_KINDS):
        parts = branch(kind)
        for view, up in enumerate((y, z)):
            image, frame = photograph(studio, *parts, x, up, work_dir)
            cell = kind * 2 + view
            put(cell, image)
            frames[kind, view] = (*frame, cell)
    branches_only = atlas.copy()

    colour, alpha = os.path.join(work_dir, "colour.png"), os.path.join(work_dir, "alpha.png")
    cv2.imwrite(colour, spread_colour(branches_only)[..., :3])
    cv2.imwrite(alpha, branches_only[..., 3])
    studio = Studio([(colour, alpha, "Branches"), (palette, None, "Bark")])
    for kind in ("Tall", "Young"):
        for number in range(3):
            height, trunk, branches = tree(kind, number + (0 if kind == "Tall" else 10))
            result = {"trunk": trunk}
            for level, (every, wider) in enumerate(((1, 1.0), (3, 1.7))):
                result[f"cards{level}"], result[f"uvs{level}"] = cards_for(branches, frames, every, wider)
            # The whole tree from three sides and the top, for far away.
            quads, places = result["cards0"], result["uvs0"]
            corners = np.concatenate([quads[:, [0, 1, 2]], quads[:, [0, 2, 3]], tube(trunk)])
            wood = len(corners) - 2 * len(quads)
            uvs = np.concatenate([places[:, [0, 1, 2]], places[:, [0, 2, 3]], np.full((wood, 3, 2), [(BARK + 0.5) / len(PALETTE), 0.5])])
            material = np.repeat([0, 1], [2 * len(quads), wood]).astype(np.int32)
            atlas[:] = branches_only
            cards, spots = [], []
            sides = [(np.array([math.cos(a), math.sin(a), 0.0]), z) for a in (0, math.pi / 3, 2 * math.pi / 3)]
            for i, (right, up) in enumerate([*sides, (x, y)]):
                image, (middle_a, middle_b, half_a, half_b, size) = photograph(studio, corners, uvs, material, right, up, work_dir)
                cell = BRANCH_KINDS * 2 + i
                put(cell, image)
                middle = right * middle_a + up * middle_b + (z * 0.62 * height if i == 3 else 0)
                cards.append(middle + SIGNS[:, :1] * half_a * right + SIGNS[:, 1:] * half_b * up)
                spots.append(cell_uvs(cell, half_a, half_b, size))
            result["cards2"], result["uvs2"] = np.array(cards), np.array(spots)
            # The needles reach above the stem, and the measured heights are of the needles.
            result["height_m"] = result["cards0"][..., 2].max()
            name = f"Pine{kind}{number}"
            np.savez_compressed(os.path.join(OUTPUT, f"{name}.npz"), **{k: np.asarray(v, np.float32) for k, v in result.items()})
            cv2.imwrite(os.path.join(OUTPUT, f"{name}.png"), spread_colour(atlas), [cv2.IMWRITE_PNG_COMPRESSION, 9])
            print(name, [len(result[f"cards{i}"]) for i in range(3)], flush=True)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
