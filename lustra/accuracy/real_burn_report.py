"""Score the spread forecast against real grass fires (Annaburroo, 1986).

Data: Gould, J., Gomes Da Cruz, M. & Sullivan, A. (2023), "1986 Annaburroo
Experimental Grassland Fire Data", v3, CSIRO, CC BY 4.0,
https://doi.org/10.25919/ycd3-w209. Download the zip, unpack it, then run

    python -m lustra.accuracy.real_burn_report <unpacked folder> [--out DIR]

Each fire is forecast from its second mapped front. Fronts one and two are
what a drone would already have seen; every later front is held out. The score
is how far the head of the fire travels from the second front to the last one.
Under Huygens propagation the head advances at compute_spread()'s maximum rate,
so head travel is rate of spread times elapsed time.

Forecasts only use wind measured up to the second front, as a live forecast
would. A second table repeats the test with the wind averaged over the whole
fire, which separates spread-model error from wind changes. Learned and
globally tuned models are scored on burn days they were not fitted to.

Some fires were also traced by hand from the published maps, to score whole
outlines through propagate_geojson() and to tune the shape of the spread.

The learned models need scikit-learn, which the app itself does not use.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import replace
from pathlib import Path
from typing import Callable, Dict

import numpy as np
import pandas as pd
import pyretechnics.fuel_models as pf
import pyretechnics.surface_fire as ps
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import LeaveOneGroupOut, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from lustra.prediction.fuel_model import get_fuel_model
from lustra.prediction.propagation import propagate_geojson
from lustra.prediction.rothermel import compute_spread
from lustra.prediction.validation import sorensen_index
from lustra.prediction.weather import WeatherSnapshot, midflame_wind_speed

_KG_M2_TO_LB_FT2 = 0.204816
_PER_CM_TO_PER_FT = 30.48
_CORNER_WINDS = ["NE2mWind.ms", "NW2mWind.ms", "SW2mWind.ms", "SE2mWind.ms"]
_OUTLINES = Path(__file__).with_name("annaburroo_outlines.json")
OUTLINE_MODELS = ("App, dry-zone fuel (GR4)", "GR4 cured x one tuned factor",
                  "Speed just seen, held constant", "Hybrid, site + seen")
_STRETCHES = [0.7, 1.0, 1.4, 1.8, 2.2, 2.6, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0]
_METERS_PER_DEG = math.pi * 6_371_000.0 / 180.0
_CURED_HERB_MOISTURE_PCT = 30.0  # at or below this, all herbaceous fuel burns as dead


def load_fires(data_dir: Path) -> pd.DataFrame:
    """One row per line-ignited fire with at least three usable fronts."""
    periods = pd.read_csv(data_dir / "Burn_Period_Data.csv", encoding="latin1")
    plots = pd.read_csv(data_dir / "Plot_Average_Data.csv", encoding="latin1").set_index("FireID")
    to_10m = (plots["10mWind.ms"] / plots["2mWind.ms"]).median()
    rows = []
    for fire_id, g in periods.groupby("FireID"):
        g = g.sort_values("TimeSinceIgn")
        if fire_id not in plots.index or len(g) < 3 or g["IgnLngth.m"].iloc[0] <= 0:
            continue
        t = g["TimeSinceIgn"].to_numpy(float)
        d = g["CumDist.m"].to_numpy(float)
        if (np.diff(t) <= 0).any() or (np.diff(d) <= 0).any():
            continue
        plot, first = plots.loc[fire_id], g.iloc[0]
        rows.append({
            "fire": fire_id, "day": int(first["Date.yymmdd"]),
            "wind10": float(g[_CORNER_WINDS].iloc[:2].to_numpy(float).mean() * to_10m),
            "wind10_whole_fire": float(plot["10mWind.ms"]),
            "temp": float(plot["Temp.C"]), "rh": float(plot["RH.%"]),
            "dfmc": float(first["DFMC.%"]), "cure": float(first["Cure.%"]),
            "height": float(first["FuelHt.m"]), "load": float(first["FuelLoad.kgm2"]),
            "savr": float(first["SAVR.cm"]), "natural": first["FuelTreat"] in ("E1", "T1"),
            "width": float(first["IgnLngth.m"]),
            "seen_ros": (d[1] - d[0]) / (t[1] - t[0]),
            "seen_dist": d[1], "horizon_s": t[-1] - t[1], "travel_m": d[-1] - d[1],
        })
    return pd.DataFrame(rows).reset_index(drop=True)


def app_ros(fire, fuel_code: str, herb_moisture_pct: float = 60.0) -> float:
    """The app's own forecast speed, m/s."""
    weather = WeatherSnapshot(0.0, 0.0, "", fire.temp, fire.rh, fire.wind10, 0.0)
    return compute_spread(get_fuel_model(fuel_code), weather,
                          live_herb_moisture_pct=herb_moisture_pct).rate_of_spread_ms


def measured_fuel_ros(fire) -> float:
    """Rothermel with the plot's measured load, height, curing and moisture."""
    cured = fire.cure / 100.0
    load = fire.load * _KG_M2_TO_LB_FT2
    sav = fire.savr * _PER_CM_TO_PER_FT
    model = dict(pf.get_fuel_model(101))
    model.update(
        delta=fire.height / 0.3048,
        w_o=(load * cured, 0.0, 0.0, 0.0, load * (1.0 - cured), 0.0),
        sigma=(sav, 109.0, 30.0, sav, sav, 0.0),
        # Net-loading weights: exp(-138/sigma) dead, exp(-500/sigma) live.
        exp_A_sigma=(math.exp(-138 / sav), math.exp(-138 / 109), math.exp(-138 / 30),
                     math.exp(-138 / sav), math.exp(-500 / sav), 0.0),
        # Curing is already applied to the loads, so switch the automatic transfer off.
        dynamic=False,
    )
    m = fire.dfmc / 100.0
    moist = pf.moisturize(model, (m, m + 0.01, m + 0.02, 0.0, 1.2, 0.9))
    wind = midflame_wind_speed(fire.wind10, fuel_bed_depth_m=fire.height) * 60.0
    still = ps.calc_surface_fire_behavior_no_wind_no_slope(moist)
    return float(ps.calc_surface_fire_behavior_max(still, wind, 0.0, 0.0, 0.0)["max_spread_rate"]) / 60.0


def csiro_ros(fire) -> float:
    """CSIRO grassland model (Cheney et al. 1998), which was fitted to these fires."""
    u = fire.wind10 * 3.6
    base, slope = (1.4, 0.838) if fire.natural else (1.1, 0.715)
    slow = 0.269 if fire.natural else 0.209
    r = base + slope * (u - 5) ** 0.844 if u > 5 else 0.054 + slow * u
    if fire.dfmc < 12:
        moisture = math.exp(-0.108 * fire.dfmc)
    elif u < 10:
        moisture = 0.684 - 0.0342 * fire.dfmc
    else:
        moisture = 0.547 - 0.0228 * fire.dfmc
    curing = 1.036 / (1 + 103.989 * math.exp(-0.0996 * (fire.cure - 20)))
    return r * moisture * curing / 3.6


def forecast_all(fires: pd.DataFrame) -> Dict[str, np.ndarray]:
    """Forecast speed (m/s) of every model for every fire."""
    def each(fn: Callable) -> np.ndarray:
        return np.array([fn(f) for f in fires.itertuples()])

    observed = np.log(fires.travel_m / fires.horizon_s).to_numpy()
    days = fires.day.to_numpy()
    cured = each(lambda f: app_ros(f, "GR4", _CURED_HERB_MOISTURE_PCT))
    base = np.log(cured)

    def unseen_days(model, x, start):
        return np.exp(start + cross_val_predict(model, x, observed - start, groups=days, cv=LeaveOneGroupOut()))

    factor = np.array([np.median((observed - base)[days != d]) for d in days])
    site = np.column_stack([np.log(fires.wind10), fires.dfmc, fires.cure, fires.height, fires.load,
                            fires.natural, np.log(fires.width)])
    seen = np.column_stack([np.log(fires.seen_ros), np.log(fires.seen_dist)])
    ridge = make_pipeline(StandardScaler(), RidgeCV(np.logspace(-2, 3, 20)))
    return {
        "App, default fuel (GR1)": each(lambda f: app_ros(f, "GR1")),
        "App, dry-zone fuel (GR4)": each(lambda f: app_ros(f, "GR4")),
        "App, GR4, grass fully cured": cured,
        "Rothermel, measured fuel": each(measured_fuel_ros),
        "GR4 cured x one tuned factor": np.exp(base + factor),
        "Speed just seen, held constant": fires.seen_ros.to_numpy(),
        "Hybrid, site only": unseen_days(ridge, np.column_stack([site, base]), base),
        "Hybrid, site + seen": unseen_days(ridge, np.column_stack([site, seen, base]), base),
        "ML without Rothermel": unseen_days(ridge, np.column_stack([site, seen]), np.zeros(len(fires))),
        "CSIRO grass model (fitted here)": each(csiro_ros),
    }


def score(fires: pd.DataFrame, speeds: Dict[str, np.ndarray]) -> pd.DataFrame:
    travel = fires.travel_m.to_numpy()
    rows = {}
    for name, ros in speeds.items():
        predicted = ros * fires.horizon_s.to_numpy()
        relative = np.abs(predicted - travel) / travel
        rows[name] = {
            "predicted/observed": np.median(predicted / travel),
            "median error %": 100 * np.median(relative),
            "mean error m": np.mean(np.abs(predicted - travel)),
            "within 30% (of fires)": 100 * np.mean(relative <= 0.30),
        }
    return pd.DataFrame(rows).T


def error_gap(fires, speeds, a: str, b: str):
    """Mean head-distance error of a minus b in metres, with a 95% interval over burn days."""
    travel, t = fires.travel_m.to_numpy(), fires.horizon_s.to_numpy()
    gap = np.abs(speeds[a] * t - travel) - np.abs(speeds[b] * t - travel)
    return day_interval(gap, fires.day.to_numpy())


def _ring(points):
    return [(x / _METERS_PER_DEG, y / _METERS_PER_DEG) for x, y in points]


def _area(points) -> float:
    x, y = np.array(points).T
    return 0.5 * abs(x @ np.roll(y, -1) - y @ np.roll(x, -1))


def grass_length_to_width(wind_10m_ms: float) -> float:
    """Published length-to-breadth ratio for grass fires, as used in CSIRO Spark.

    https://research.csiro.au/spark/resources/model-library/csiro-grassland-models
    """
    kmh = wind_10m_ms * 3.6
    return 1.1 * kmh ** 0.464 if kmh >= 5.0 else 1.0


def outline_forecast(fire, traced: dict, ros: float, stretch=1.0):
    """(overlap, newly burnt area / observed) for one traced fire, through the app's propagation.

    Heading comes from the two fronts already seen. ``stretch`` multiplies
    Rothermel's length-to-width ratio: above 1 the fire spreads less to the
    sides and rear while the head keeps its speed. ``stretch="grass"`` replaces
    the ratio with the published grass-fire one (see grass_length_to_width).
    """
    early, late = traced["early_front"], traced["late_front"]
    weather = WeatherSnapshot(0.0, 0.0, "", fire.temp, fire.rh, fire.wind10, (traced["heading_deg"] + 180) % 360)
    shape = compute_spread(get_fuel_model("GR4"), weather, live_herb_moisture_pct=_CURED_HERB_MOISTURE_PCT)
    ratio = (grass_length_to_width(fire.wind10) if stretch == "grass"
             else max(1.0, shape.length_to_width_ratio * stretch))
    spread = replace(shape, rate_of_spread_ms=float(ros), length_to_width_ratio=ratio,
                     eccentricity=math.sqrt(1.0 - 1.0 / ratio ** 2))
    geojson = {"features": [{"properties": {"track_id": 0},
                             "geometry": {"type": "Polygon", "coordinates": [_ring(early)]}}]}
    found = propagate_geojson(geojson, horizons_s=[traced["horizon_s"]], spread_fn=lambda *_: spread)["features"]
    if not found:  # the app reports nothing when the fire barely grows
        return sorensen_index(_ring(early), _ring(late), grid_resolution_m=1.0), 0.0
    overlap = sorensen_index(found[0]["geometry"]["coordinates"][0], _ring(late), grid_resolution_m=1.0)
    grown = (found[0]["properties"]["area_m2"] - _area(early)) / (_area(late) - _area(early))
    return overlap, grown


def outline_scores(fires: pd.DataFrame, speeds: Dict[str, np.ndarray]):
    """Score every speed model on the traced fires, with three shapes.

    Plain is Rothermel's own ellipse, grass is the published grass-fire ratio
    (nothing fitted here), and tuned is one number per speed model, the length-to-width
    stretch, chosen on the other burn days.
    """
    traced = json.loads(_OUTLINES.read_text(encoding="utf-8"))["fires"]
    names = list(traced)
    rows = fires.set_index("fire").loc[names]
    where = [fires.index[fires.fire == n][0] for n in names]
    days = rows.day.to_numpy()
    true_speed = []
    for n in names:
        heading = math.radians(traced[n]["heading_deg"])
        along = np.array([math.sin(heading), math.cos(heading)])
        ahead = (np.array(traced[n]["late_front"]) @ along).max() - (np.array(traced[n]["early_front"]) @ along).max()
        true_speed.append(ahead / traced[n]["horizon_s"])
    candidates = {k: speeds[k][where] for k in OUTLINE_MODELS}
    candidates["Perfect head speed (reference)"] = np.array(true_speed)

    summary, detail = {}, pd.DataFrame({"fire": names, "day": days})
    for name, ros in candidates.items():
        grid = np.array([[outline_forecast(rows.loc[n], traced[n], r, k) for k in _STRETCHES]
                         for n, r in zip(names, ros)])
        chosen = np.array([grid[days != d, :, 0].mean(axis=0).argmax() for d in days])
        each = np.arange(len(names))
        plain, fixed = grid[each, _STRETCHES.index(1.0)], grid[each, chosen]
        grass = np.array([outline_forecast(rows.loc[n], traced[n], r, "grass") for n, r in zip(names, ros)])
        summary[name] = {
            "overlap": plain[:, 0].mean(), "new area/observed": np.median(plain[:, 1]),
            "overlap, grass shape": grass[:, 0].mean(), "area, grass shape": np.median(grass[:, 1]),
            "overlap, tuned shape": fixed[:, 0].mean(), "area, tuned shape": np.median(fixed[:, 1]),
            "stretch": np.median(np.array(_STRETCHES)[chosen]),
        }
        detail[f"{name} | plain"] = plain[:, 0]
        detail[f"{name} | grass shape"], detail[f"{name} | tuned shape"] = grass[:, 0], fixed[:, 0]
    return pd.DataFrame(summary).T, detail


def day_interval(gap: np.ndarray, days: np.ndarray, n: int = 4000):
    """Mean of ``gap`` with a 95% interval from resampling whole burn days."""
    by_day = [gap[days == d] for d in np.unique(days)]
    rng = np.random.default_rng(0)
    draws = [np.concatenate([by_day[i] for i in rng.integers(len(by_day), size=len(by_day))]).mean()
             for _ in range(n)]
    return gap.mean(), *np.percentile(draws, [2.5, 97.5])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("data_dir", type=Path)
    parser.add_argument("--out", type=Path, help="folder for the report and per-fire CSV")
    args = parser.parse_args()

    fires = load_fires(args.data_dir)
    speeds = forecast_all(fires)
    outlines, detail = outline_scores(fires, speeds)
    lines = [
        "Spread forecast vs. real grass fires (Annaburroo, 1986)",
        f"{len(fires)} fires on {fires.day.nunique()} burn days; forecast horizon median "
        f"{fires.horizon_s.median():.0f} s (range {fires.horizon_s.min():.0f}-{fires.horizon_s.max():.0f} s); "
        f"observed head travel median {fires.travel_m.median():.0f} m",
        "", "Wind measured up to the start of the forecast", score(fires, speeds).round(2).to_string(),
        "", "Wind averaged over the whole fire (not available to a live forecast)",
        score(fires, forecast_all(fires.assign(wind10=fires.wind10_whole_fire))).round(2).to_string(),
        "", f"Whole outlines, {len(detail)} traced fires (overlap = Dice, 1 is perfect; area = median ratio)",
        outlines.round(2).to_string(),
        "", "Difference in mean error, metres (95% interval, resampling burn days)",
    ]
    hybrid = "Hybrid, site + seen"
    for other in ("App, dry-zone fuel (GR4)", "GR4 cured x one tuned factor", "Speed just seen, held constant",
                  "ML without Rothermel"):
        mean, lo, hi = error_gap(fires, speeds, hybrid, other)
        lines.append(f"  {hybrid} minus {other}: {mean:+.1f} ({lo:+.1f} to {hi:+.1f})")
    days = detail.day.to_numpy()
    lines += ["", "Difference in outline overlap (95% interval, resampling burn days)"]
    for a, b in (
        ("Speed just seen, held constant | grass shape", "Speed just seen, held constant | plain"),
        ("Hybrid, site + seen | grass shape", "Hybrid, site + seen | plain"),
        ("Hybrid, site + seen | tuned shape", "Hybrid, site + seen | grass shape"),
        ("Hybrid, site + seen | grass shape", "Speed just seen, held constant | grass shape"),
        ("Hybrid, site + seen | grass shape", "App, dry-zone fuel (GR4) | plain"),
    ):
        mean, lo, hi = day_interval((detail[a] - detail[b]).to_numpy(), days)
        lines.append(f"  {a} minus {b}: {mean:+.3f} ({lo:+.3f} to {hi:+.3f})")
    lines.append("")
    long = (fires.horizon_s >= fires.horizon_s.median()).to_numpy()
    for label, mask in (("shorter", ~long), ("longer", long)):
        half = score(fires[mask], {k: v[mask] for k, v in speeds.items()})["mean error m"]
        lines.append(f"  {label} half of horizons, mean error m: " + ", ".join(
            f"{k} {half[k]:.0f}" for k in (hybrid, "Speed just seen, held constant", "GR4 cured x one tuned factor")))
    report = "\n".join(lines)
    print(report)
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "real_burn_accuracy_report.txt").write_text(report + "\n", encoding="utf-8")
        table = fires.assign(**{f"ros {k}": v for k, v in speeds.items()})
        table.to_csv(args.out / "real_burn_forecasts.csv", index=False)
        detail.to_csv(args.out / "real_burn_outlines.csv", index=False)


if __name__ == "__main__":
    main()
