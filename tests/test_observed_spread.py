import math

import pytest

from lustra.prediction import PredictionEngine, SpreadObserver, WeatherSnapshot, compute_spread, get_fuel_model

M = math.pi * 6_371_000.0 / 180.0
WEST_WIND = WeatherSnapshot(0.0, 0.0, "", 30.0, 30.0, 5.0, 270.0)  # pushes fire east
EVERYTHING = [(-300, -300), (300, -300), (300, 300), (-300, 300)]


def lonlat(points):
    return [[x / M, y / M] for x, y in points]


def fire(right, left=-20.0, track_id=1):
    ring = lonlat([(left, -10), (right, -10), (right, 10), (left, 10), (left, -10)])
    return {"type": "Feature", "properties": {"track_id": track_id},
            "geometry": {"type": "Polygon", "coordinates": [ring]}}


def fires(*features):
    return {"type": "FeatureCollection", "features": list(features)}


def observe(*frames):
    observer = SpreadObserver()
    for t, geojson, view in frames:
        observer.add(geojson, lonlat(view), t)
    return observer


def reach_east(forecast):
    return max(p[0] for p in forecast["features"][0]["geometry"]["coordinates"][0]) * M


def test_measures_head_speed():
    observer = observe((0, fires(fire(0)), EVERYTHING), (30, fires(fire(30)), EVERYTHING))
    assert observer.head_speed_ms(1, 90.0) == pytest.approx(1.0, rel=1e-3)


def test_ignores_growth_that_was_out_of_view():
    only_west = [(-300, -300), (5, -300), (5, 300), (-300, 300)]
    observer = observe((0, fires(fire(0)), only_west), (30, fires(fire(30)), EVERYTHING))
    assert observer.head_speed_ms(1, 90.0) is None


def test_ignores_merging_with_another_known_fire():
    before = fires(fire(0), fire(40, left=25, track_id=2))
    observer = observe((0, before, EVERYTHING), (30, fires(fire(39)), EVERYTHING))
    assert observer.head_speed_ms(1, 90.0) is None


@pytest.mark.parametrize("seconds, metres", [(10, 30), (30, 2), (30, 0)])
def test_needs_enough_time_and_growth(seconds, metres):
    observer = observe((0, fires(fire(0)), EVERYTHING), (seconds, fires(fire(metres)), EVERYTHING))
    assert observer.head_speed_ms(1, 90.0) is None


def test_forecast_uses_observed_speed_and_falls_back_without_it():
    engine = PredictionEngine(weather_override=WEST_WIND)
    now = fires(fire(30))
    observer = observe((0, fires(fire(0)), EVERYTHING), (30, now, EVERYTHING))
    corrected = engine.predict(now, horizons_min=[1.0], observer=observer)
    assert reach_east(corrected) == pytest.approx(90.0, abs=1.5)
    assert corrected["features"][0]["properties"]["speed_factor"] > 1.0

    plain = engine.predict(now, horizons_min=[1.0])
    unseen = engine.predict(now, horizons_min=[1.0], observer=SpreadObserver())
    assert plain == unseen
    assert plain["features"][0]["properties"]["speed_factor"] == 1.0


def test_grass_shape_only_changes_grass_and_not_the_head_speed():
    for code, changes in (("GR4", True), ("SH5", False)):
        fuel = get_fuel_model(code)
        new, old = compute_spread(fuel, WEST_WIND), compute_spread(fuel, WEST_WIND, grass_shape=False)
        assert new.rate_of_spread_ms == old.rate_of_spread_ms
        assert (new.length_to_width_ratio > old.length_to_width_ratio) == changes


def test_observed_speed_fades_back_to_rothermel():
    now = fires(fire(30))
    observer = observe((0, fires(fire(0)), EVERYTHING), (30, now, EVERYTHING))

    def growth(memory_s, minutes, seen):
        engine = PredictionEngine(weather_override=WEST_WIND, observed_speed_memory_s=memory_s)
        return reach_east(engine.predict(now, horizons_min=[minutes], observer=seen)) - 30.0

    plain, held, fading = growth(600.0, 60.0, None), growth(1e9, 60.0, observer), growth(600.0, 60.0, observer)
    assert min(plain, held) < fading < max(plain, held)
    assert abs(fading - plain) < abs(held - plain) / 2
