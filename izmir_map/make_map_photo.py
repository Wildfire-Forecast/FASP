"""Draw the bird's-eye photo behind the dashboard's map: map_photo_<row>_<col>.jpg.

    python izmir_map/make_map_photo.py

The colours are the real Sentinel-2 photo (photo.png), which has one point per
10 m. Everything finer comes from the simulated level itself: each tree and shrub
is drawn where the level has it, with its height and shadow, so the map shows the
same trees as the drone's camera. Run it again after changing the site or the plants.
"""

import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from lustra.world.plants import place_plants  # noqa: E402
from lustra.world.models import PLANTS, plant  # noqa: E402
from lustra.world.terrain import HALF_SIZE_M, load_izmir  # noqa: E402

PIXEL_M = 0.5
TILES = 4  # per side
SIZE = int(2 * HALF_SIZE_M / PIXEL_M)
# The satellite passes in the late morning, with the sun in the south-east.
SUN_FROM_DEG, SUN_HEIGHT_DEG = 145.0, 55.0
LEAF_COLOUR = np.float32([0.023, 0.050, 0.034])  # blue, green, red: median of the photo's forest
BRIGHTNESS = 3.2  # the raw photo is as dark as the ground really is
HAZE = 0.012


def plant_heights() -> np.ndarray:
    """Height of the tree tops above the ground, north up."""
    rng = np.random.default_rng(0)
    top = np.zeros((SIZE, SIZE), np.float32)
    lumps = cv2.GaussianBlur(rng.standard_normal((512, 512)).astype(np.float32), (0, 0), 1.2)
    lumps = 0.16 * lumps / lumps.std()
    for name, plants in place_plants(load_izmir()).items():
        kind = name.removeprefix("SM_Lustra")
        if kind not in PLANTS or kind in ("GrassTuft", "GrassPatch"):
            continue
        leaves = plant(kind, 0)[-1].positions
        # Few twigs reach the full width of the crown.
        radius, height = np.percentile(np.hypot(leaves[:, 0], leaves[:, 1]), 80), leaves[:, 2].max()
        cols = (plants.positions[:, 0] + HALF_SIZE_M) / PIXEL_M
        rows = (HALF_SIZE_M - plants.positions[:, 1]) / PIXEL_M
        for col, row, r, h in zip(cols, rows, radius * plants.scales[:, 0] / PIXEL_M, height * plants.scales[:, 2]):
            c0, c1 = max(int(col - r), 0), min(int(col + r) + 2, SIZE)
            r0, r1 = max(int(row - r), 0), min(int(row + r) + 2, SIZE)
            x, y = np.arange(c0, c1) + 0.5 - col, np.arange(r0, r1) + 0.5 - row
            i, j = r0 % 480, c0 % 480
            away = (x[None] ** 2 + y[:, None] ** 2) / r ** 2 + lumps[i:i + r1 - r0, j:j + c1 - c0]
            np.maximum(top[r0:r1, c0:c1], h * (1.0 - 0.45 * away) * (away < 1.0), out=top[r0:r1, c0:c1])
    return top


def main() -> None:
    top = plant_heights()
    terrain = load_izmir()
    axis = (np.arange(SIZE // 8) + 0.5) * PIXEL_M * 8 - HALF_SIZE_M
    ground = cv2.resize(terrain.height(*np.meshgrid(axis, axis[::-1])).astype(np.float32), (SIZE, SIZE),
                        interpolation=cv2.INTER_CUBIC)
    ground = cv2.GaussianBlur(ground, (0, 0), 4.0 / PIXEL_M)  # hides the edges of the elevation grid

    turn, up = np.deg2rad(SUN_FROM_DEG), np.deg2rad(SUN_HEIGHT_DEG)
    to_sun = np.sin(turn), -np.cos(turn)  # image columns, rows
    light = np.full_like(top, np.sin(up))
    for surface, steepness in ((ground, 1.0), (cv2.GaussianBlur(top, (0, 0), 1.0), 0.35)):
        for axis_index, toward in ((1, to_sun[0]), (0, to_sun[1])):
            light -= np.gradient(surface, PIXEL_M, axis=axis_index) * steepness * toward * np.cos(up)
    light = np.clip(light / np.sin(up), 0.35, 1.25)

    # A point is in the shade if something towards the sun is higher than the sun's ray.
    shade = np.zeros_like(top)
    for distance in np.arange(1.0, 17.0, 1.0):
        move = np.float32([[1, 0, -to_sun[0] * distance / PIXEL_M], [0, 1, -to_sun[1] * distance / PIXEL_M]])
        blocker = cv2.warpAffine(top, move, (SIZE, SIZE)) - distance * np.tan(up)
        np.maximum(shade, np.clip((blocker - top) / 1.5, 0.0, 1.0), out=shade)
    light *= 1.0 - 0.5 * cv2.GaussianBlur(shade, (0, 0), 0.8)
    light *= 1.0 - 0.38 * np.clip(top / 3.0, 0.0, 1.0)  # leaves are darker than soil

    # Keep the satellite's own brightness over anything as wide as its pixels.
    light /= cv2.GaussianBlur(light, (0, 0), 12.0 / PIXEL_M)
    colour = cv2.imread(os.path.join(HERE, "photo.png")).astype(np.float32) / 255.0
    colour = np.where(colour <= 0.04045, colour / 12.92, ((colour + 0.055) / 1.055) ** 2.4).astype(np.float32)
    step = SIZE // TILES
    for row in range(TILES):
        for col in range(TILES):
            part = np.s_[row * step:(row + 1) * step, col * step:(col + 1) * step]
            to_photo = colour.shape[0] / SIZE
            map_x, map_y = np.meshgrid((np.arange(part[1].start, part[1].stop) + 0.5) * to_photo - 0.5,
                                       (np.arange(part[0].start, part[0].stop) + 0.5) * to_photo - 0.5)
            smooth = cv2.remap(colour, map_x.astype(np.float32), map_y.astype(np.float32), cv2.INTER_CUBIC,
                               borderMode=cv2.BORDER_REPLICATE)
            # A lone tree is too small for the satellite, which saw mostly the soil around it.
            leaves = 0.7 * np.clip(top[part][..., None] / 1.5, 0.0, 1.0)
            smooth = smooth * (1.0 - leaves) + np.minimum(smooth, LEAF_COLOUR) * leaves
            linear = np.clip((smooth - HAZE) * BRIGHTNESS * light[part][..., None], 0.0, 1.0)
            srgb = np.where(linear <= 0.0031308, 12.92 * linear, 1.055 * linear ** (1 / 2.4) - 0.055)
            cv2.imwrite(os.path.join(HERE, f"map_photo_{row}_{col}.jpg"), np.round(255 * srgb).astype(np.uint8),
                        [cv2.IMWRITE_JPEG_QUALITY, 72])


if __name__ == "__main__":
    main()
