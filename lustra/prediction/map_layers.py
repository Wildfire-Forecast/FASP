"""Fuel and terrain read from local GeoTIFFs, for forecasts that cross varied ground.

Any raster rasterio can open will do. Fuel rasters must hold Scott and Burgan
model numbers (for example the CC BY ZAFM maps of Mediterranean Europe,
https://doi.org/10.5281/zenodo.18788338). Terrain rasters hold elevation in
metres (for example Copernicus GLO-30).
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import numpy as np

from lustra.prediction.fuel_model import FuelModel, get_fuel_model, get_fuel_model_by_number
from lustra.prediction.terrain import TerrainSample, slope_and_aspect

_METERS_PER_DEG = math.pi * 6_371_000.0 / 180.0
_BLOCK = 256


class _Raster:
    """Nearest-cell lookup by latitude and longitude, reading and caching one block at a time."""

    def __init__(self, path: str) -> None:
        import rasterio  # only needed when map layers are used
        from rasterio.warp import transform

        self._window = rasterio.windows.Window
        self._transform = transform
        self._data = rasterio.open(path)
        self._geographic = self._data.crs is None or self._data.crs.is_geographic
        self._to_cell = ~self._data.transform
        self._height, self._width, self._nodata = self._data.height, self._data.width, self._data.nodata
        self._blocks: Dict[Tuple[int, int], np.ndarray] = {}

    def value(self, latitude: float, longitude: float) -> Optional[float]:
        """The cell's value, or None outside the raster or where it has no data."""
        x, y = longitude, latitude
        if not self._geographic:
            xs, ys = self._transform("EPSG:4326", self._data.crs, [longitude], [latitude])
            x, y = xs[0], ys[0]
        col_f, row_f = self._to_cell * (x, y)
        row, col = math.floor(row_f), math.floor(col_f)
        if not (0 <= row < self._height and 0 <= col < self._width):
            return None
        key = (row // _BLOCK, col // _BLOCK)
        block = self._blocks.get(key)
        if block is None:
            block = self._data.read(1, window=self._window(
                key[1] * _BLOCK, key[0] * _BLOCK,
                min(_BLOCK, self._width - key[1] * _BLOCK),
                min(_BLOCK, self._height - key[0] * _BLOCK)))
            self._blocks[key] = block
        value = float(block[row % _BLOCK, col % _BLOCK])
        return None if math.isnan(value) or value == self._nodata else value


class RasterFuelMap:
    """Fuel classifier backed by a raster; unknown cells use ``fallback_code``."""

    def __init__(self, path: str, *, fallback_code: str) -> None:
        self._raster = _Raster(path)
        self._fallback = get_fuel_model(fallback_code)

    def __call__(self, latitude: float, longitude: float) -> FuelModel:
        value = self._raster.value(latitude, longitude)
        return self._fallback if value is None else (get_fuel_model_by_number(int(value)) or self._fallback)


class RasterTerrain:
    """Slope and aspect from an elevation raster; same interface as TerrainProvider."""

    def __init__(self, path: str, *, neighbor_spacing_m: float = 60.0) -> None:
        self._raster = _Raster(path)
        self.neighbor_spacing_m = float(neighbor_spacing_m)

    def get(self, latitude: float, longitude: float) -> TerrainSample:
        d_lat = self.neighbor_spacing_m / _METERS_PER_DEG
        d_lon = d_lat / max(0.1, math.cos(math.radians(latitude)))
        center, north, south, east, west = (
            self._raster.value(latitude + dy, longitude + dx)
            for dy, dx in ((0, 0), (d_lat, 0), (-d_lat, 0), (0, d_lon), (0, -d_lon)))
        if None in (center, north, south, east, west):
            return TerrainSample(latitude, longitude, center or 0.0, 0.0, 0.0)
        slope_deg, aspect_deg = slope_and_aspect(north, south, east, west, self.neighbor_spacing_m)
        return TerrainSample(latitude, longitude, center, slope_deg, aspect_deg)
