"""Download the real Izmir data behind the map and write the small rasters next to this file.

Only needed to change the site; the results are in the repository.

    pip install rasterio scipy
    python izmir_map/download.py

Sources, all free to use and share with attribution (see README.md):
Copernicus GLO-30 elevation, Meta/WRI 1 m canopy height, ESA WorldCover 2021
and one cloud-free Sentinel-2 image from 16 August 2018. The canopy heights are
from 2019, and much of this forest was gone by 2024, so a newer image wouldn't match.
"""

import json
import os
import sys

import cv2
import numpy as np
import rasterio
from rasterio.transform import from_origin
from rasterio.warp import Resampling, reproject
from scipy.ndimage import gaussian_filter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from lustra.world.terrain import CELL_M, FAR_CELL_M, FAR_HALF_SIZE_M, HALF_SIZE_M, ORIGIN_LAT, ORIGIN_LON  # noqa: E402

ELEVATION = ("https://copernicus-dem-30m.s3.amazonaws.com/"
             "Copernicus_DSM_COG_10_N38_00_E027_00_DEM/Copernicus_DSM_COG_10_N38_00_E027_00_DEM.tif")
CANOPY = "https://dataforgood-fb-data.s3.amazonaws.com/forests/v1/alsgedi_global_v6_float/chm/122100310.tif"
COVER = ("https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/"
         "ESA_WorldCover_10m_2021_v200_N36E027_Map.tif")
PHOTO = ("https://sentinel-cogs.s3.us-west-2.amazonaws.com/sentinel-s2-l2a-cogs/35/S/NC/2018/8/"
         "S2A_35SNC_20180816_1_L2A/B0{}.tif")
# GLO-30 is a surface model: over forest the radar sees part of the canopy.
CANOPY_SHARE_IN_ELEVATION = 0.6


def read(url: str, half_size_m: float, cell_m: float, resampling: Resampling) -> np.ndarray:
    """The raster around the origin, north up, on a grid of cell_m."""
    n = int(round(2 * half_size_m / cell_m))
    out = np.zeros((n, n), np.float32)
    with rasterio.open(url) as source:
        reproject(
            rasterio.band(source, 1), out, resampling=resampling,
            dst_transform=from_origin(-half_size_m, half_size_m, cell_m, cell_m),
            dst_crs=f"+proj=aeqd +lat_0={ORIGIN_LAT} +lon_0={ORIGIN_LON} +datum=WGS84 +units=m",
        )
    return out


def photo(half_size_m: float, cell_m: float) -> np.ndarray:
    """Surface reflectance as 8-bit sRGB (in OpenCV's BGR order)."""
    bands = [read(PHOTO.format(band), half_size_m, cell_m, Resampling.cubic) for band in (2, 3, 4)]
    reflectance = np.clip(np.stack(bands, -1) / 10000.0, 0.0, 1.0)
    return np.round(255 * np.where(reflectance <= 0.0031308, 12.92 * reflectance,
                                   1.055 * reflectance ** (1 / 2.4) - 0.055)).astype(np.uint8)


def main() -> None:
    # One extra cell on each side: heights sit on cell corners, so interpolate from centres.
    half = HALF_SIZE_M + CELL_M / 2
    canopy = read(CANOPY, half, CELL_M, Resampling.average)
    surface = read(ELEVATION, half, CELL_M, Resampling.cubic_spline)
    ground = surface - CANOPY_SHARE_IN_ELEVATION * gaussian_filter(canopy, 30.0 / CELL_M)
    ground = gaussian_filter(ground, 8.0 / CELL_M)
    cv2.imwrite(os.path.join(HERE, "elevation_dm.png"), np.round(ground * 10).astype(np.uint16))
    cv2.imwrite(os.path.join(HERE, "canopy_dm.png"), np.clip(np.round(canopy * 10), 0, 255).astype(np.uint8))
    cover = read(COVER, half, CELL_M, Resampling.nearest)
    cv2.imwrite(os.path.join(HERE, "cover.png"), cover.astype(np.uint8))
    cv2.imwrite(os.path.join(HERE, "photo.png"), photo(HALF_SIZE_M, 8.0))

    far_half = FAR_HALF_SIZE_M + FAR_CELL_M / 2
    far = read(ELEVATION, far_half, FAR_CELL_M, Resampling.average)
    cv2.imwrite(os.path.join(HERE, "far_elevation_dm.png"), np.round(np.maximum(far, 0) * 10).astype(np.uint16))
    cv2.imwrite(os.path.join(HERE, "far_photo.jpg"), photo(FAR_HALF_SIZE_M, 16.0), [cv2.IMWRITE_JPEG_QUALITY, 90])
    print(json.dumps({"lowest_m": round(float(ground.min()), 1), "highest_m": round(float(ground.max()), 1)}))


if __name__ == "__main__":
    main()
