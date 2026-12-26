"""End-to-end fire spread prediction.

PredictionEngine ties weather, fuel-model classification, terrain,
Rothermel and propagation together. It consumes the FireTracker
GeoJSON output and optionally the dry-zone tracker output, so dry
polygons drive a heavier fuel model inside their footprint.
"""

from __future__ import annotations

import math
import os
import statistics
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple, Union

from lustra.prediction.fuel_model import FuelModel, classify_drone_class, get_fuel_model
from lustra.prediction.map_layers import RasterFuelMap, RasterTerrain
from lustra.prediction.observed_speed import SpreadObserver, point_in_ring
from lustra.prediction.propagation import (
    PropagationConfig, SpreadFn, propagate_geojson,
)
from lustra.prediction.rothermel import SpreadResult, compute_spread
from lustra.prediction.terrain import TerrainProvider, TerrainSample
from lustra.prediction.weather import WeatherProvider, WeatherSnapshot


FuelClassifier = Callable[[float, float], FuelModel]


def _default_fuel_classifier(_lat: float, _lon: float) -> FuelModel:
    return classify_drone_class("default")


def build_dry_zone_fuel_classifier(
    dry_geojson: Optional[Dict],
    *,
    inside_fuel_code: str = "GR4",
    outside: FuelClassifier = _default_fuel_classifier,
) -> FuelClassifier:
    """Classifier that returns a faster-spreading fuel model inside dry polygons.

    Drone "dry zone" detections are interpreted as patches of cured dry
    grass; inside any polygon Feature in ``dry_geojson`` -> ``GR4``
    (moderate-load dry grass), elsewhere -> whatever ``outside`` says.
    """
    inside_fuel = get_fuel_model(inside_fuel_code)
    rings: List[List[List[float]]] = []
    if dry_geojson:
        for feature in dry_geojson.get("features", []):
            geom = feature.get("geometry") or {}
            if geom.get("type") != "Polygon":
                continue
            coords = geom.get("coordinates") or []
            if coords:
                rings.append(coords[0])

    def _fn(latitude: float, longitude: float) -> FuelModel:
        for ring in rings:
            if point_in_ring(longitude, latitude, ring):
                return inside_fuel
        return outside(latitude, longitude)

    return _fn


@dataclass
class PredictionEngine:
    weather_provider: WeatherProvider = field(default_factory=WeatherProvider)
    terrain_provider: Optional[Union[TerrainProvider, RasterTerrain]] = None
    fuel_classifier: FuelClassifier = field(default=_default_fuel_classifier)
    propagation_config: PropagationConfig = field(default_factory=PropagationConfig)
    canopy_cover_frac: float = 0.0
    canopy_height_m: float = 0.0
    live_herb_moisture_pct: float = 60.0
    live_woody_moisture_pct: float = 90.0
    use_terrain: bool = False
    weather_override: Optional[WeatherSnapshot] = None
    # How long an observed speed is trusted: the correction to Rothermel's
    # (log) speed decays with this time constant.
    observed_speed_memory_s: float = 1800.0

    def __post_init__(self) -> None:
        if self.use_terrain and self.terrain_provider is None:
            self.terrain_provider = TerrainProvider()

    @classmethod
    def with_maps(cls, maps_dir: str, **kwargs) -> "PredictionEngine":
        """Engine that uses ``fuel.tif`` and ``elevation.tif`` from ``maps_dir`` where they exist."""
        fuel_path = os.path.join(maps_dir, "fuel.tif")
        elevation_path = os.path.join(maps_dir, "elevation.tif")
        if os.path.exists(fuel_path):
            kwargs["fuel_classifier"] = RasterFuelMap(fuel_path, fallback_code=classify_drone_class("default").code)
        if os.path.exists(elevation_path):
            kwargs.update(use_terrain=True, terrain_provider=RasterTerrain(elevation_path))
        return cls(**kwargs)

    def predict(
        self,
        fire_geojson: Dict,
        *,
        horizons_min: Sequence[float] = (15.0, 30.0, 60.0),
        dry_geojson: Optional[Dict] = None,
        observer: Optional[SpreadObserver] = None,
    ) -> Dict:
        """Forecast perimeters for every fire polygon.

        With an ``observer``, a fire whose head has been seen advancing is
        forecast at that observed speed: Rothermel's rates are scaled by
        observed / predicted, and that correction fades out over
        ``observed_speed_memory_s``. Once part of a fire's edge has been seen
        advancing, only the edges that advanced (or were not in view) spread;
        edges seen standing still stay put. Fires without a usable observation keep
        Rothermel's own speed. Each forecast's ``speed_factor`` property is the
        correction at the start (1.0 means uncorrected).
        """
        horizons_s = [float(h) * 60.0 for h in horizons_min if h > 0]
        if not horizons_s or not fire_geojson.get("features"):
            return {"type": "FeatureCollection", "features": []}

        classifier = self.fuel_classifier
        if dry_geojson is not None and dry_geojson.get("features"):
            classifier = build_dry_zone_fuel_classifier(dry_geojson, outside=self.fuel_classifier)
        spread_fn = self._build_spread_fn(classifier)
        features = []
        for feature in fire_geojson["features"]:
            factor, quiet_edge = 1.0, None
            if observer is not None:
                factor = self._observed_factor(feature, spread_fn, observer)
                quiet_edge = observer.quiet_edge(int(feature.get("properties", {}).get("track_id", 0)))
            found = propagate_geojson(
                {"features": [feature]}, horizons_s=horizons_s, spread_fn=spread_fn,
                config=self.propagation_config, method="huygens",
                speed_factor=self._fading(factor) if factor != 1.0 else None,
                quiet_edge=quiet_edge,
            )["features"]
            for f in found:
                f["properties"]["speed_factor"] = round(factor, 3)
            features.extend(found)
        return {"type": "FeatureCollection", "features": features}

    def _fading(self, factor: float) -> Callable[[float, float], float]:
        """Mean speed correction over a time span, decaying from ``factor`` to 1."""
        log_factor = math.log(factor)

        def mean_factor(start_s: float, end_s: float) -> float:
            n = 8
            times = (start_s + (end_s - start_s) * (i + 0.5) / n for i in range(n))
            return sum(math.exp(log_factor * math.exp(-t / self.observed_speed_memory_s)) for t in times) / n

        return mean_factor

    @staticmethod
    def _observed_factor(feature: Dict, spread_fn: SpreadFn, observer: SpreadObserver) -> float:
        """Observed head speed over Rothermel's, or 1.0 when there is nothing to compare.

        Rothermel's side is the median around the outline, so a single map cell
        of unusual fuel cannot set the correction for the whole fire.
        """
        geometry = feature.get("geometry") or {}
        if geometry.get("type") != "Polygon" or not geometry.get("coordinates"):
            return 1.0
        ring = geometry["coordinates"][0]
        spreads = [spread_fn(p[1], p[0]) for p in ring[:: max(1, len(ring) // 100)]]
        spreads = [s for s in spreads if s.rate_of_spread_ms > 0.0 and math.isfinite(s.direction_of_max_spread_deg)]
        if not spreads:
            return 1.0
        east = sum(math.sin(math.radians(s.direction_of_max_spread_deg)) for s in spreads)
        north = sum(math.cos(math.radians(s.direction_of_max_spread_deg)) for s in spreads)
        heading = math.degrees(math.atan2(east, north)) % 360.0
        predicted = statistics.median(s.rate_of_spread_ms for s in spreads)
        observed = observer.head_speed_ms(int(feature.get("properties", {}).get("track_id", 0)), heading)
        return observed / predicted if observed is not None else 1.0

    def diagnose(self, latitude: float, longitude: float) -> Tuple[FuelModel, WeatherSnapshot, Optional[TerrainSample], SpreadResult]:
        fuel = self.fuel_classifier(latitude, longitude)
        weather = self.weather_override if self.weather_override is not None else self.weather_provider.get(latitude, longitude)
        terrain = self.terrain_provider.get(latitude, longitude) if self.use_terrain and self.terrain_provider else None
        slope_deg = terrain.slope_deg if terrain else 0.0
        aspect_deg = terrain.aspect_deg if terrain else 0.0
        spread = compute_spread(
            fuel, weather, slope_deg=slope_deg, aspect_deg=aspect_deg,
            canopy_cover_frac=self.canopy_cover_frac, canopy_height_m=self.canopy_height_m,
            live_herb_moisture_pct=self.live_herb_moisture_pct,
            live_woody_moisture_pct=self.live_woody_moisture_pct,
        )
        return fuel, weather, terrain, spread

    def _build_spread_fn(self, classifier: FuelClassifier) -> SpreadFn:
        weather = self.weather_provider
        terrain = self.terrain_provider if self.use_terrain else None
        canopy_cover = self.canopy_cover_frac
        canopy_height = self.canopy_height_m
        herb = self.live_herb_moisture_pct
        woody = self.live_woody_moisture_pct
        override = self.weather_override

        def _fn(latitude: float, longitude: float) -> SpreadResult:
            fuel = classifier(latitude, longitude)
            snapshot = override if override is not None else weather.get(latitude, longitude)
            if terrain is not None:
                t = terrain.get(latitude, longitude)
                slope_deg, aspect_deg = t.slope_deg, t.aspect_deg
            else:
                slope_deg, aspect_deg = 0.0, 0.0
            return compute_spread(
                fuel, snapshot, slope_deg=slope_deg, aspect_deg=aspect_deg,
                canopy_cover_frac=canopy_cover, canopy_height_m=canopy_height,
                live_herb_moisture_pct=herb, live_woody_moisture_pct=woody,
            )

        return _fn
