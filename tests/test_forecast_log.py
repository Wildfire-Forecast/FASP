import json

import pytest

from lustra.accuracy.forecast_log import append_forecast
from lustra.prediction import PredictionEngine, WeatherSnapshot
from lustra.vision.fire_tracker import FireTracker


def test_forecasts_are_logged_in_world_coordinates(tmp_path):
    square = [(10.0, 20.0), (30.0, 20.0), (30.0, 40.0), (10.0, 40.0)]
    tracker = FireTracker()
    ring = [tracker.world_xy_to_lonlat(p) for p in square + square[:1]]
    mapped = {"type": "FeatureCollection", "features": [
        {"type": "Feature", "properties": {"track_id": 7}, "geometry": {"type": "Polygon", "coordinates": [ring]}}]}
    west_wind = WeatherSnapshot(38.0, 27.0, "", 30.0, 30.0, 5.0, 270.0)
    predicted = PredictionEngine(weather_override=west_wind).predict(mapped, horizons_min=[1.0, 2.0])

    to_xy = tracker.lonlat_converter()
    tracker.origin_lon += 1.0  # moving the map later must not shift the log
    path = tmp_path / "forecasts.jsonl"
    append_forecast(str(path), 1000.0, mapped, predicted, to_xy)

    record = json.loads(path.read_text())
    assert record["mapped_outlines"][0]["track_id"] == 7
    for logged, true in zip(record["mapped_outlines"][0]["outline_xy"], square):
        assert logged == pytest.approx(true, abs=1e-3)
    assert [f["valid_at_unix"] for f in record["forecasts"]] == [1060.0, 1120.0]
    near, far = (f["outline_xy"] for f in record["forecasts"])
    assert 30.0 < max(x for x, _ in near) < max(x for x, _ in far)
    assert min(x for x, _ in far) > 0.0
