import math

import numpy as np
import pytest

from lustra.prediction import PredictionEngine, SpreadResult, WeatherSnapshot, propagate_huygens
from lustra.prediction.fuel_model import get_fuel_model_by_number

M = math.pi * 6_371_000.0 / 180.0
U_SHAPE = [(0, 0), (300, 0), (300, 300), (200, 300), (200, 100), (100, 100), (100, 300), (0, 300)]  # 70,000 m2


def lonlat(points):
    return [(x / M, y / M) for x, y in points]


def eastward(speed_ms):
    return SpreadResult(speed_ms, 90.0, 0.0, 0.0, 4.0, math.sqrt(1 - 1 / 16), 0.0, 5.0)


def test_concave_outline_is_not_filled_in():
    found = propagate_huygens(lonlat(U_SHAPE), track_id=1, horizons_s=[60], spread_fn=lambda *_: eastward(0.05))
    assert 70_000 < found[0].area_m2 < 75_000  # the convex hull would be 90,000


def test_head_distance_matches_speed_and_horizons_nest():
    square = lonlat([(0, 0), (20, 0), (20, 20), (0, 20)])
    found = propagate_huygens(square, track_id=1, horizons_s=[900, 1800, 3600], spread_fn=lambda *_: eastward(0.5))
    reach = [max(p[0] for p in f.ring_lonlat) * M - 20 for f in found]
    assert reach == pytest.approx([450, 900, 1800], rel=0.02)


def test_fire_stops_at_nonburnable_ground():
    def spread(_lat, lon):
        return eastward(0.5) if lon * M < 200 else SpreadResult.zero()

    square = lonlat([(0, 0), (20, 0), (20, 20), (0, 20)])
    found = propagate_huygens(square, track_id=1, horizons_s=[3600], spread_fn=spread, max_step_s=60)
    assert max(p[0] for p in found[0].ring_lonlat) * M < 200 + 0.5 * 60 + 1


def test_every_standard_fuel_model_resolves():
    assert get_fuel_model_by_number(102).code == "GR2"
    assert get_fuel_model_by_number(165).code == "TU5" and get_fuel_model_by_number(165).is_burnable
    assert not get_fuel_model_by_number(98).is_burnable
    assert get_fuel_model_by_number(0) is None


def test_engine_reads_fuel_and_elevation_maps(tmp_path):
    rasterio = pytest.importorskip("rasterio")
    cell = 30 / M
    transform = rasterio.transform.from_origin(-50 * cell, 50 * cell, cell, cell)
    fuel = np.full((100, 100), 104, dtype="uint16")
    fuel[:, 60:] = 98
    ramp = np.repeat(np.arange(100, 0, -1, dtype="float32")[:, None] * 10, 100, axis=1)  # rises northward
    for name, data in (("fuel", fuel), ("elevation", ramp)):
        with rasterio.open(tmp_path / f"{name}.tif", "w", driver="GTiff", height=100, width=100, count=1,
                           dtype=data.dtype, crs="EPSG:4326", transform=transform) as f:
            f.write(data, 1)
    calm = WeatherSnapshot(0.0, 0.0, "", 30.0, 30.0, 0.01, 270.0)
    engine = PredictionEngine.with_maps(str(tmp_path), weather_override=calm)
    fuel_here, _, terrain, spread = engine.diagnose(0.0, 0.0)
    assert fuel_here.code == "GR4"
    assert terrain.slope_deg == pytest.approx(math.degrees(math.atan(10 / 30)), abs=0.5)
    assert spread.direction_of_max_spread_deg % 360 == pytest.approx(0.0, abs=1.0)  # uphill
    assert not engine.diagnose(0.0, 20 * cell)[0].is_burnable
