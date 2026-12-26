"""Log of the app's forecasts, in the world coordinates of ``true_fire_outlines.jsonl``."""

from __future__ import annotations

import json
from typing import Callable, Dict, Sequence, Tuple

LonLatToXY = Callable[[Sequence[float]], Tuple[float, float]]


def append_forecast(path: str, made_at_unix: float, mapped: Dict, predicted: Dict, lonlat_to_xy: LonLatToXY) -> None:
    """Append one forecast as a JSON line.

    ``mapped_outlines`` are the fires as the drone had mapped them when the
    forecast was made; ``forecasts`` holds one outline per fire and horizon, and
    ``valid_at_unix`` is the moment to compare it with. Outlines are (x, y) in
    metres, without repeating the first point.
    """
    def outline(feature: Dict):
        return [list(lonlat_to_xy(p)) for p in feature["geometry"]["coordinates"][0][:-1]]

    record = {
        "timestamp_unix": made_at_unix,
        "mapped_outlines": [
            {"track_id": f["properties"].get("track_id"), "outline_xy": outline(f)}
            for f in mapped["features"] if f["geometry"]["type"] == "Polygon"
        ],
        "forecasts": [
            {
                "track_id": f["properties"]["track_id"],
                "horizon_min": f["properties"]["horizon_min"],
                "valid_at_unix": made_at_unix + f["properties"]["horizon_s"],
                "speed_factor": f["properties"]["speed_factor"],
                "area_m2": f["properties"]["area_m2"],
                "outline_xy": outline(f),
            }
            for f in predicted["features"]
        ],
    }
    with open(path, "a", encoding="utf-8") as out:
        out.write(json.dumps(record) + "\n")
