"""Draw the plant and ground textures and write them next to this file.

    python izmir_map/make_plant_textures.py

pine_needles.png  2 x 2 sprays of Turkish red pine (Pinus brutia) needles, colour and opacity
maquis.png        2 x 2 leafy shrub sprays (kermes oak and the like)
grass_tuft.png    2 x 2 tufts of summer-dry grass
pine_bark.jpg, ground_litter.jpg, ground_grass.jpg, ground_soil.jpg  tiling surfaces
"""

import os

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SIZE, SCALE = 512, 2  # drawn larger, then shrunk, for soft edges


class Sheet:
    """Opaque strokes on a transparent image, later strokes on top."""

    def __init__(self, size=SIZE):
        self.n = size * SCALE
        self.size = size
        self.colour = np.zeros((self.n, self.n, 3), np.uint8)
        self.mask = np.zeros((self.n, self.n), np.uint8)

    def line(self, a, b, rgb, width):
        p, q = (tuple(int(round(v * self.n)) for v in point) for point in (a, b))
        bgr = tuple(float(np.clip(v, 0, 255)) for v in rgb[::-1])
        thickness = max(1, int(round(width * self.n)))
        cv2.line(self.colour, p, q, bgr, thickness, cv2.LINE_8)
        cv2.line(self.mask, p, q, 255, thickness, cv2.LINE_8)

    def leaf(self, at, angle, length, width, rgb):
        centre = tuple(int(round(v * self.n)) for v in at)
        axes = (max(1, int(length * self.n / 2)), max(1, int(width * self.n / 2)))
        bgr = tuple(float(np.clip(v, 0, 255)) for v in rgb[::-1])
        for image, value in ((self.colour, bgr), (self.mask, 255)):
            cv2.ellipse(image, centre, axes, np.degrees(angle), 0, 360, value, -1)

    def image(self):
        # Spread colour into the empty pixels, so shrinking doesn't darken the edges.
        filled = cv2.inpaint(cv2.resize(self.colour, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_NEAREST),
                             255 - cv2.resize(self.mask, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_NEAREST), 3,
                             cv2.INPAINT_TELEA)
        filled = cv2.resize(filled, (self.n, self.n), interpolation=cv2.INTER_LINEAR)
        colour = np.where(self.mask[..., None] > 0, self.colour, filled)
        shrink = dict(dsize=(self.size, self.size), interpolation=cv2.INTER_AREA)
        return np.dstack([cv2.resize(colour, **shrink), cv2.resize(self.mask, **shrink)])


def pine_spray(rng):
    """A branch end seen from the side, growing up from the bottom centre."""
    sheet = Sheet()
    twigs = [((0.5, 0.99), (0.5 + rng.uniform(-0.05, 0.05), 0.30))]
    base, tip = np.array(twigs[0][0]), np.array(twigs[0][1])
    for i in range(8):
        start = base + (tip - base) * (0.15 + 0.1 * i)
        side = 1 if i % 2 else -1
        angle = -np.pi / 2 + side * rng.uniform(0.5, 1.0)
        reach = rng.uniform(0.22, 0.32) * (1.05 - 0.05 * i)
        twigs.append((tuple(start), tuple(start + reach * np.array([np.cos(angle), np.sin(angle)]))))
    for a, b in twigs:
        sheet.line(a, b, (88, 66, 48), 0.009)
    strokes = []
    for a, b in twigs:
        a, b = np.array(a), np.array(b)
        along = np.arctan2(*(b - a)[::-1])
        # Needles stand in tufts with gaps between them. Without the gaps a spray looks like one
        # broad leaf from the air.
        for t in np.linspace(0.45, 1.0, 4) + rng.uniform(-0.04, 0.04, 4):
            for _ in range(48):
                angle = along + rng.normal(0, 0.75)
                strokes.append((a + (b - a) * min(t, 1.0), angle, rng.uniform(0.07, 0.13)))
    rng.shuffle(strokes)
    for i, (at, angle, length) in enumerate(strokes):
        light = 0.55 + 0.55 * i / len(strokes) + rng.uniform(-0.08, 0.08)
        green = np.array([92, 118, 52]) if rng.random() > 0.06 else np.array([140, 112, 62])
        end = at + length * np.array([np.cos(angle), np.sin(angle)])
        sheet.line(at, end, green * light, 0.0042)
    return sheet.image()


def maquis_spray(rng):
    sheet = Sheet()
    stems = []
    for angle in np.linspace(-2.5, -0.65, 9) + rng.uniform(-0.1, 0.1, 9):
        end = np.array([0.5, 0.97]) + rng.uniform(0.55, 0.85) * np.array([0.62 * np.cos(angle), np.sin(angle)])
        stems.append((np.array([0.5, 0.97]), end))
        sheet.line((0.5, 0.97), end, (92, 74, 58), 0.007)
    leaves = []
    for a, b in stems:
        for t in np.linspace(0.25, 1.0, 50):
            for _ in range(9):
                leaves.append(a + (b - a) * t + rng.normal(0, 0.033, 2))
    rng.shuffle(leaves)
    for i, at in enumerate(leaves):
        light = 0.45 + 0.65 * i / len(leaves) + rng.uniform(-0.1, 0.1)
        sheet.leaf(at, rng.uniform(0, 3.14), rng.uniform(0.016, 0.028), rng.uniform(0.009, 0.015),
                   np.array([88, 104, 56]) * light)
    return sheet.image()


def grass_tuft(rng):
    sheet = Sheet()
    for i in range(170):
        root = np.array([0.5 + rng.normal(0, 0.09), 0.985])
        lean = (root[0] - 0.5) * 2.2 + rng.normal(0, 0.16)
        height = rng.uniform(0.35, 0.9)
        light = 0.6 + 0.45 * i / 170 + rng.uniform(-0.08, 0.08)
        colour = np.array([196, 170, 112]) * light
        previous = root
        for t in np.linspace(0.2, 1, 6):
            point = root + height * np.array([lean * t ** 1.8, -t * (1 - 0.18 * abs(lean) * t)])
            sheet.line(previous, point, colour, 0.0055 * (1.15 - t))
            previous = point
    return sheet.image()


def two_by_two(draw, seed):
    rng = np.random.default_rng(seed)
    cells = [draw(rng) for _ in range(4)]
    return np.vstack([np.hstack(cells[:2]), np.hstack(cells[2:])])


def tiling_noise(n, cells, rng, stretch=1):
    grid = rng.random((cells, cells * stretch), dtype=np.float32)
    grid = np.pad(grid, 3, mode="wrap")
    ys, xs = np.mgrid[0:n, 0:n].astype(np.float32) / n
    return cv2.remap(grid, xs * cells * stretch + 3, ys * cells + 3, cv2.INTER_CUBIC)


def fractal(n, first, octaves, rng, stretch=1):
    total = sum(0.55 ** o * tiling_noise(n, first * 2 ** o, rng, stretch) for o in range(octaves))
    return total / sum(0.55 ** o for o in range(octaves))


def wrap_line(image, a, angle, length, rgb, width):
    """A straight stroke that continues on the opposite side of the image."""
    n = image.shape[0]
    b = a + length * np.array([np.cos(angle), np.sin(angle)])
    bgr = tuple(float(np.clip(v, 0, 255)) for v in np.asarray(rgb)[::-1])
    for dx in (-n, 0, n):
        for dy in (-n, 0, n):
            p, q = a + (dx, dy), b + (dx, dy)
            if max(p[0], q[0]) >= 0 and min(p[0], q[0]) < n and max(p[1], q[1]) >= 0 and min(p[1], q[1]) < n:
                cv2.line(image, tuple(int(v) for v in p), tuple(int(v) for v in q), bgr, width, cv2.LINE_AA)


def ground(base_rgb, variation, seed):
    rng = np.random.default_rng(seed)
    n = 1024
    shade = 1 + variation * 2 * (fractal(n, 4, 7, rng) - 0.5) + 0.10 * rng.standard_normal((n, n))
    return (np.clip(shade, 0.3, 1.7)[..., None] * np.array(base_rgb[::-1], np.float32)).clip(0, 255).astype(np.uint8), rng


def litter():
    """Fallen pine needles, twigs and a few cones."""
    image, rng = ground((104, 78, 56), 0.5, 1)
    for i in range(9000):
        light = rng.uniform(0.55, 1.35)
        wrap_line(image, rng.uniform(0, 1024, 2), rng.uniform(0, 6.28), rng.uniform(22, 48),
                  np.array([150, 108, 72]) * light, 1)
    for _ in range(60):
        wrap_line(image, rng.uniform(0, 1024, 2), rng.uniform(0, 6.28), rng.uniform(40, 130), (88, 74, 62), 3)
    return image


def dry_grass():
    image, rng = ground((158, 134, 92), 0.45, 2)
    for _ in range(12000):
        light = rng.uniform(0.6, 1.3)
        wrap_line(image, rng.uniform(0, 1024, 2), rng.normal(-1.57, 0.8), rng.uniform(12, 40),
                  np.array([188, 164, 112]) * light, 1)
    return image


def soil():
    image, rng = ground((172, 146, 116), 0.4, 3)
    for _ in range(1500):
        at, radius = rng.uniform(8, 1016, 2), rng.uniform(1.5, 7)
        light = rng.uniform(0.8, 1.2)
        centre = tuple(int(v) for v in at)
        axes = (int(radius) + 1, int(radius * rng.uniform(0.5, 0.9)) + 1)
        turn = rng.uniform(0, 180)
        cv2.ellipse(image, (centre[0] + 2, centre[1] + 2), axes, turn, 0, 360, (62, 78, 92), -1, cv2.LINE_AA)
        cv2.ellipse(image, centre, axes, turn, 0, 360, tuple(float(v) * light for v in (150, 172, 188)), -1, cv2.LINE_AA)
    return image


def bark():
    rng = np.random.default_rng(4)
    n = 512
    plates = fractal(n, 3, 5, rng, stretch=3)
    cracks = np.clip(np.abs(plates - 0.5) * 9, 0, 1)
    grain = fractal(n, 8, 5, rng)
    rgb = np.array([134, 92, 68]) * (0.32 + 0.68 * cracks[..., None]) * (0.7 + 0.6 * grain[..., None])
    return rgb[..., ::-1].clip(0, 255).astype(np.uint8)


if __name__ == "__main__":
    for name, draw, seed in (("pine_needles", pine_spray, 10), ("maquis", maquis_spray, 11), ("grass_tuft", grass_tuft, 12)):
        cv2.imwrite(os.path.join(HERE, f"{name}.png"), two_by_two(draw, seed))
    for name, draw in (("pine_bark", bark), ("ground_litter", litter), ("ground_grass", dry_grass), ("ground_soil", soil)):
        cv2.imwrite(os.path.join(HERE, f"{name}.jpg"), draw(), [cv2.IMWRITE_JPEG_QUALITY, 88])
