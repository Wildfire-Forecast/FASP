"""Draw flames and smoke and write their textures next to this file.

    python izmir_map/make_fire_textures.py

flame.png     8 x 8 frames of a looping flame, colour and opacity
smoke.png     4 x 4 smoke puffs, brightness and opacity
"""

import os

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
FRAMES, FRAME_PX = 64, 256


def looping_noise(rng, cells_x: int, cells_y: int, width: int, height: int) -> np.ndarray:
    """Smooth noise that repeats vertically, so it can scroll upwards forever."""
    grid = rng.random((cells_y, cells_x + 4), dtype=np.float32)
    grid = np.vstack([grid[-2:], grid, grid[:2]])
    ys, xs = np.mgrid[0:height, 0:width].astype(np.float32)
    return cv2.remap(grid, 1.5 + xs / width * cells_x, 2 + ys / height * cells_y, cv2.INTER_CUBIC)


def flame_layer(seed: int) -> np.ndarray:
    """Heat (0 to 1) of one sheet of flame per frame; row 0 is the top."""
    rng = np.random.default_rng(seed)
    n = FRAME_PX
    ys, xs = np.mgrid[0:n, 0:n].astype(np.float32) / n
    up = 1 - ys
    # Each octave rises a whole number of its own periods per loop. Small details rise faster.
    octaves = [(looping_noise(rng, cx, cy, 2 * n, tall * n), tall, rise, w) for cx, cy, tall, rise, w in
               ((6, 5, 2, 2, 0.50), (12, 12, 2, 3, 0.27), (26, 28, 2, 4, 0.15), (54, 60, 2, 5, 0.08))]
    sway = looping_noise(rng, 3, 4, n, 2 * n)
    tongues = [(rng.uniform(0.24, 0.76), rng.uniform(0.06, 0.13), rng.uniform(0.45, 0.95), rng.uniform(0, 6.28),
                int(rng.integers(1, 4))) for _ in range(7)]
    frames = []
    for i in range(FRAMES):
        phase = i / FRAMES
        rows = (ys * n + phase * 2 * n).astype(np.float32) % (2 * n)
        bend = cv2.remap(sway, xs * n, rows, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP) - 0.5
        x = xs + bend * 0.42 * up ** 0.8
        noise = np.zeros((n, n), np.float32)
        for image, tall, rise, weight in octaves:
            rows = (ys * n + phase * rise * tall * n).astype(np.float32) % (tall * n)
            noise += weight * cv2.remap(image, (x * n + n / 2).astype(np.float32), rows, cv2.INTER_LINEAR,
                                        borderMode=cv2.BORDER_WRAP)
        body = np.zeros((n, n), np.float32)
        for at, width, tall, start, beats in tongues:
            reach = tall * (0.78 + 0.22 * np.sin(2 * np.pi * beats * phase + start))
            level = np.clip(up / reach, 0, 1.2)
            narrow = width * (1.15 - 0.95 * level) + 1e-3
            shape = np.exp(-((x - at) / np.maximum(narrow, 0.012)) ** 2)
            body = np.maximum(body, np.maximum(1 - level, 0) ** 0.55 * shape)
        base = np.exp(-(up / 0.08) ** 2) * np.exp(-((xs - 0.5) / 0.26) ** 2)
        heat = np.maximum(body, 0.5 * base) * 1.45 - (noise * 2.3 - 0.45) * (0.62 + 0.75 * up)
        frames.append(np.clip(heat, 0, 1))
    return np.stack(frames)


def flame_sheet() -> np.ndarray:
    n = FRAME_PX
    layers = [flame_layer(seed) for seed in (1, 2, 3)]
    sheet = np.zeros((8 * n, 8 * n, 4), np.uint8)
    edge = np.clip(np.minimum(np.arange(n), np.arange(n)[::-1]) / 20, 0, 1)
    # A soft, rounded lower edge: the ground under a fire is never a straight line.
    across = (np.arange(n) + 0.5) / n * 2 - 1
    foot = np.clip((np.arange(n)[::-1, None] - 34 * across ** 2) / 40, 0, 1)
    tip = np.clip(np.arange(n) / 40, 0, 1)[:, None]
    for i in range(FRAMES):
        clear = np.ones((n, n), np.float32)
        colour = np.zeros((n, n, 3), np.float32)
        for layer in layers:
            heat = layer[i]
            # Deep red at the cool rim, orange, then yellow in the hottest parts.
            rgb = np.stack([np.clip(0.55 + heat * 1.6, 0, 1), np.clip(heat * 0.95 - 0.02, 0, 0.80),
                            np.clip(heat * 0.9 - 0.55, 0, 0.35)], -1)
            alpha = np.clip(heat * 2.4, 0, 1) ** 1.3 * 0.8
            colour += (clear * alpha)[..., None] * rgb
            clear *= 1 - alpha
        alpha = 1 - clear
        rgb = colour / np.maximum(alpha, 1e-3)[..., None]
        frame = np.dstack([rgb[..., ::-1], alpha * edge * foot * tip])
        r, c = divmod(i, 8)
        sheet[r * n:(r + 1) * n, c * n:(c + 1) * n] = np.round(255 * np.clip(frame, 0, 1))
    return sheet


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
