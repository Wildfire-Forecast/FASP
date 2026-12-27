"""Make the flames and smoke and write their textures next to this file.

    python izmir_map/make_fire_textures.py

This takes about half an hour, because it simulates the burning gas in 3D.

flame.png     4 looping flames of 64 frames, colour and opacity, from a simulated fire
smoke.png     4 x 4 smoke puffs, brightness and opacity
"""

import os
import sys
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

import cv2
import numpy as np
from scipy import fft
from scipy.ndimage import gaussian_filter, map_coordinates, zoom

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from lustra.world.layout import FLAME_COLUMNS, FLAME_FRAMES, FLAME_VARIANTS  # noqa: E402

FLAME_WIDTH_PX, FLAME_HEIGHT_PX = 128, 256
FLAME_SEEDS = range(1, 1 + FLAME_VARIANTS // 2)
FRAMES_PER_S = 24
WARM_UP_FRAMES, BLEND_FRAMES = 30, 12
SIMULATION_CELLS = 112  # across; twice as many upwards


# --- A small fire, simulated ------------------------------------------------

class Fire:
    """Burning gas in a box one unit wide and deep and two units high.

    A stable-fluids solver (Stam 1999): hot gas rises, spreads as it burns and is stirred by
    gusts. ``fuel`` is 1 where the gas has just left the ground and 0 where it has burnt out.
    Arrays are indexed [up, y, x]. The sides wrap around, but nothing hot gets that far.
    """

    STEPS_PER_FRAME = 4
    BURN_RATE, LIFT, SWELL, GUSTS = 0.85, 11.0, 6.5, 13.0
    UPDRAFT, INDRAFT = 1.0, 1.5

    def __init__(self, seed: int, n: int = SIMULATION_CELLS):
        self.n, self.seed = n, seed
        self.shape = (2 * n, n, n)
        self.dt = 1.0 / FRAMES_PER_S / self.STEPS_PER_FRAME
        self.steps = 0
        self.pool = ThreadPoolExecutor(4)
        self.grid = np.meshgrid(*(np.arange(size, dtype=np.float32) for size in self.shape), indexing="ij")
        waves = np.meshgrid(fft.fftfreq(2 * n), fft.fftfreq(n), fft.rfftfreq(n), indexing="ij")
        self.waves = [np.sin(2 * np.pi * w).astype(np.float32) for w in waves]
        self.waves_squared = sum(w * w for w in self.waves)
        self.waves_squared[self.waves_squared < 1e-9] = 1.0
        self.velocity = [np.zeros(self.shape, np.float32) for _ in range(3)]
        self.fuel, self.heat = np.zeros(self.shape, np.float32), np.zeros(self.shape, np.float32)

        rng = np.random.default_rng(seed)
        self.patches = [(0.19 * np.sqrt(rng.random()), rng.uniform(0, 6.28), rng.uniform(0.05, 0.14),
                         rng.uniform(0, 6.28), rng.uniform(1.5, 4.5)) for _ in range(14)]
        up = self.grid[0] / (2 * n)
        self.x, self.y = self.grid[2] / n - 0.5, self.grid[1] / n - 0.5
        self.near_ground = np.clip(1 - 2 * up, 0, 1)
        self.top = np.clip((up - 0.86) / 0.12, 0, 1)
        sides = np.clip((np.maximum(abs(self.x), abs(self.y)) - 0.45) / 0.05, 0, 1)
        self.calm = 1 - 0.5 * np.maximum(self.top, sides)
        self.gusts = {}

    def _gust(self, moment: float, axis: int) -> np.ndarray:
        """Smooth random push along one axis, new five times a second."""
        first, share = int(moment * 5), moment * 5 % 1
        for i in (first, first + 1):
            if (i, axis) not in self.gusts:
                rng = np.random.default_rng([self.seed, i, axis])
                coarse = rng.normal(size=[size // 4 for size in self.shape]).astype(np.float32)
                coarse = gaussian_filter(coarse, self.n / 88, mode="wrap")
                self.gusts[i, axis] = zoom(coarse / coarse.std(), 4, order=1, grid_mode=True, mode="grid-wrap")
        self.gusts = {key: value for key, value in self.gusts.items() if key[0] >= first}
        return self.gusts[first, axis] * (1 - share) + self.gusts[first + 1, axis] * share

    def _project(self, velocity, swelling):
        """The nearest flow whose gas swells only where it burns."""
        parts = list(self.pool.map(fft.rfftn, velocity))
        source = 1j * fft.rfftn(swelling - swelling.mean()) / self.n
        pressure = (sum(w * part for w, part in zip(self.waves, parts)) + source) / self.waves_squared
        return list(self.pool.map(
            lambda pair: fft.irfftn(pair[1] - pair[0] * pressure, s=self.shape).astype(np.float32), zip(self.waves, parts)))

    def _carried(self, quantity, back, forth, sharp):
        value = map_coordinates(quantity, back, order=1, mode="grid-wrap")
        if not sharp:
            return value
        # MacCormack: undo most of the blur of one step, within bounds.
        blur = 0.5 * (quantity - map_coordinates(value, forth, order=1, mode="grid-wrap"))
        bound = 0.35 * abs(value) + 0.03
        return value + np.clip(blur, -bound, bound)

    def step(self) -> None:
        moment, dt, n = self.steps * self.dt, self.dt, self.n
        self.steps += 1
        ground = np.zeros((n, n), np.float32)
        for reach, angle, radius, start, beat in self.patches:  # each flares up and dies down
            strength = 0.62 + 0.55 * np.sin(beat * moment + start) + 0.25 * np.sin(2.7 * beat * moment + 2 * start)
            away = np.hypot(self.x[0] - reach * np.cos(angle), self.y[0] - reach * np.sin(angle)) / radius
            ground = np.maximum(ground, np.clip(strength, 0, 1.1) * np.clip(1.6 * (1 - away), 0, 1))
        ground = ground * np.random.default_rng([self.seed, self.steps]).uniform(0.75, 1.25, (n, n)).astype(np.float32)
        bed = slice(0, max(2, n // 32))
        self.fuel[bed] = np.maximum(self.fuel[bed], np.minimum(ground, 1))
        self.heat[bed] = np.maximum(self.heat[bed], ground)

        hot = np.clip(2 * self.heat, 0, 1)
        velocity = [v + dt * self.GUSTS * self._gust(moment, axis) * hot for axis, v in enumerate(self.velocity)]
        velocity[0] += dt * self.LIFT * self.heat
        velocity[0][0] = 0
        burning = self.fuel * np.clip(self.heat, 0, 1) * (self.fuel < 0.9)
        velocity = self._project([v * self.calm for v in velocity], self.SWELL * burning)

        # Everything drifts up and towards the middle with the air the fire draws in.
        wind = (velocity[0] + self.UPDRAFT, velocity[1] - self.INDRAFT * self.y * self.near_ground,
                velocity[2] - self.INDRAFT * self.x * self.near_ground)
        back = [g - dt * n * w for g, w in zip(self.grid, wind)]
        forth = [g + dt * n * w for g, w in zip(self.grid, wind)]
        jobs = [self.pool.submit(self._carried, q, back, forth, i > 2)
                for i, q in enumerate((*velocity, self.fuel, self.heat))]
        *self.velocity, fuel, heat = (job.result() for job in jobs)
        self.fuel = np.clip(fuel - dt * self.BURN_RATE, 0, 1) * (1 - self.top)
        self.heat = np.clip(heat * (1 - 1.6 * dt) - 0.1 * dt, 0, 2) * (1 - self.top)

    def frame(self) -> np.ndarray:
        for _ in range(self.STEPS_PER_FRAME):
            self.step()
        return self.fuel


def look_through(fuel: np.ndarray, axis: int) -> np.ndarray:
    """The flames seen from one side: (up, across, 4) colour times opacity, and opacity."""
    slices = np.moveaxis(fuel, axis, 0)
    clear = np.ones(slices.shape[1:], np.float32)
    colour = np.zeros((*slices.shape[1:], 3), np.float32)
    for s in slices:
        alpha = 1 - np.exp(-np.clip(3 * s, 0, 1) * np.clip(20 * (s - 0.02), 0, 1) * 15.0 / len(slices))
        # Deep orange at the cool rim, yellow in the hottest parts.
        rgb = np.stack([np.clip(0.55 + 1.2 * s, 0, 1), np.clip(0.06 + 0.85 * s, 0, 0.84), np.clip(0.6 * s - 0.28, 0, 0.3)], -1)
        colour += (clear * alpha)[..., None] * rgb
        clear *= 1 - alpha
    return np.dstack([colour, 1 - clear])


def flames_of(seed: int) -> list:
    """Two different loops from one simulated fire, seen from two sides."""
    fire, loops = Fire(seed), []
    for _ in range(WARM_UP_FRAMES):
        fire.frame()
    for axis in (1, 2):
        views = [look_through(fire.frame(), axis) for _ in range(FLAME_FRAMES + BLEND_FRAMES)]
        # Fade the start of the loop in over what comes after its end.
        for i in range(BLEND_FRAMES):
            share = (i + 0.5) / BLEND_FRAMES
            views[i] = share * views[i] + (1 - share) * views[FLAME_FRAMES + i]
        loops.append(views[:FLAME_FRAMES])
    return loops


def flame_sheet() -> np.ndarray:
    """One loop after another, FLAME_COLUMNS frames to a row."""
    with ProcessPoolExecutor(2) as pool:
        loops = [loop for pair in pool.map(flames_of, FLAME_SEEDS) for loop in pair]
    across = (np.arange(FLAME_WIDTH_PX) + 0.5) / FLAME_WIDTH_PX * 2 - 1
    up = np.arange(FLAME_HEIGHT_PX)[:, None] + 0.5
    # A soft, rounded lower edge: the ground under a fire is never a straight line.
    foot = np.clip((up - 9 * across ** 2) / 11, 0, 1)
    sides = np.clip((1 - abs(across)) / 0.12, 0, 1)
    top = np.clip((FLAME_HEIGHT_PX - up) / 16, 0, 1)
    sheet = np.zeros((len(loops) * FLAME_FRAMES // FLAME_COLUMNS * FLAME_HEIGHT_PX, FLAME_COLUMNS * FLAME_WIDTH_PX, 4), np.uint8)
    for i, view in enumerate(view for loop in loops for view in loop):
        view = cv2.resize(view, (FLAME_WIDTH_PX, FLAME_HEIGHT_PX), interpolation=cv2.INTER_CUBIC).clip(0, 1)
        rgb = view[..., :3] / np.maximum(view[..., 3:], 1e-3)
        frame = np.dstack([rgb[..., ::-1], view[..., 3] * foot * sides * top])[::-1]
        row, col = (k * size for k, size in zip(divmod(i, FLAME_COLUMNS), (FLAME_HEIGHT_PX, FLAME_WIDTH_PX)))
        sheet[row:row + FLAME_HEIGHT_PX, col:col + FLAME_WIDTH_PX] = np.round(255 * frame.clip(0, 1))
    # The filtered smaller copies of the picture mix in the colour of clear pixels, so give them a flame's.
    sheet[sheet[..., 3] == 0, :3] = (10, 60, 190)
    return sheet


# --- Smoke ------------------------------------------------------------------

def cloud_noise(n: int, rng, octaves: int = 6, first: int = 3) -> np.ndarray:
    total, weight = np.zeros((n, n), np.float32), 0.0
    for o in range(octaves):
        cells = first * 2 ** o
        grid = rng.random((cells + 3, cells + 3), dtype=np.float32)
        total += cv2.resize(grid, (n, n), interpolation=cv2.INTER_CUBIC) * 0.55 ** o
        weight += 0.55 ** o
    return total / weight


def smoke_sheet() -> np.ndarray:
    """Billowing puffs built from many small lit balls, brighter on the sunny upper left."""
    n = 256
    ys, xs = np.mgrid[0:n, 0:n].astype(np.float32) / n * 2 - 1
    sheet = np.zeros((4 * n, 4 * n, 4), np.uint8)
    for i in range(16):
        rng = np.random.default_rng(100 + i)
        height = np.full((n, n), -1.0, np.float32)
        for _ in range(90):
            angle, reach = rng.uniform(0, 6.28), 0.58 * np.sqrt(rng.random())
            radius = rng.uniform(0.12, 0.34) * (1.1 - 0.7 * reach)
            d2 = (xs - reach * np.cos(angle)) ** 2 + (ys - reach * np.sin(angle)) ** 2
            height = np.maximum(height, np.sqrt(np.maximum(radius ** 2 - d2, 0)) + 0.35 * (1 - reach) - (d2 > radius ** 2) * 2)
        lumps = cloud_noise(n, rng)
        body = cv2.GaussianBlur(np.maximum(height, 0) + 0.22 * (lumps - 0.5), (0, 0), 5)
        gy, gx = np.gradient(body * n / 2)
        light = np.clip((0.55 + 0.5 * gx + 0.75 * gy) / np.sqrt(1 + gx ** 2 + gy ** 2), 0, 1.2)
        light = cv2.GaussianBlur(light, (0, 0), 5) * 0.42 + 0.48
        density = cv2.GaussianBlur((height > 0).astype(np.float32), (0, 0), 16) * np.clip(lumps * 3.0 - 0.75, 0, 1)
        rim = np.clip((1 - np.hypot(xs, ys)) / 0.25, 0, 1)
        r, c = divmod(i, 4)
        grey = np.clip(light, 0, 1)
        sheet[r * n:(r + 1) * n, c * n:(c + 1) * n] = np.round(255 * np.dstack([grey, grey, grey, np.clip(density * rim, 0, 1)]))
    return sheet


if __name__ == "__main__":
    cv2.imwrite(os.path.join(HERE, "flame.png"), flame_sheet())
    cv2.imwrite(os.path.join(HERE, "smoke.png"), smoke_sheet())
