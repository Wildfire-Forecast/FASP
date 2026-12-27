"""Download the real roads and buildings of the map and write settlement.json next to this file.

Only needed to change the site; the result is in the repository.

    pip install pyarrow shapely pyproj
    python izmir_map/download_settlement.py

Source: Overture Maps (OpenStreetMap contributors and Microsoft's building footprints),
under the Open Database Licence (ODbL). settlement.json stays under that licence.
"""

import json
import os
import sys

import pyarrow.compute as pc
import pyarrow.dataset as ds
import shapely
from pyarrow import fs
from pyproj import Transformer

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from lustra.world.terrain import HALF_SIZE_M, ORIGIN_LAT, ORIGIN_LON  # noqa: E402

RELEASE = "2026-12-16.0"
# Typical widths in metres: the data rarely has them.
WIDTH_M = {"residential": 6.0, "unclassified": 6.0, "service": 4.0, "track": 3.5, "footway": 1.5, "path": 1.5}


def read(theme: str, kind: str, columns):
    """The rows whose bounding box touches the map."""
    reach_lat, reach_lon = 1.1 * HALF_SIZE_M / 111000.0, 1.1 * HALF_SIZE_M / 87000.0
    bucket = fs.S3FileSystem(anonymous=True, region="us-west-2", proxy_options=os.environ.get("HTTPS_PROXY") or None)
    data = ds.dataset(f"overturemaps-us-west-2/release/{RELEASE}/theme={theme}/type={kind}/", filesystem=bucket, format="parquet")
    near = ((pc.field("bbox", "xmin") < ORIGIN_LON + reach_lon) & (pc.field("bbox", "xmax") > ORIGIN_LON - reach_lon)
            & (pc.field("bbox", "ymin") < ORIGIN_LAT + reach_lat) & (pc.field("bbox", "ymax") > ORIGIN_LAT - reach_lat))
    return data.to_table(filter=near, columns=columns).to_pylist()


def main() -> None:
    to_metres = Transformer.from_crs(4326, f"+proj=aeqd +lat_0={ORIGIN_LAT} +lon_0={ORIGIN_LON} +datum=WGS84 +units=m", always_xy=True)
    area = shapely.box(-HALF_SIZE_M, -HALF_SIZE_M, HALF_SIZE_M, HALF_SIZE_M)

    def shape(row):
        return shapely.transform(shapely.from_wkb(row["geometry"]), lambda p: list(zip(*to_metres.transform(p[:, 0], p[:, 1]))))

    def rounded(points):
        return [[round(float(x), 1), round(float(y), 1)] for x, y in points]

    roads = []
    for row in read("transportation", "segment", ["geometry", "class", "road_surface"]):
        if row["class"] not in WIDTH_M:
            continue
        surfaces = {s["value"] for s in row["road_surface"] or []}
        paved = "unpaved" not in surfaces and row["class"] in ("residential", "unclassified", "service")
        line = shapely.intersection(shape(row), area.buffer(10))
        for part in getattr(line, "geoms", [line]):
            if part.length > 1:
                roads.append({"width_m": WIDTH_M[row["class"]], "paved": paved, "line": rounded(part.coords)})
    buildings = []
    for row in read("buildings", "building", ["geometry"]):
        whole = shape(row)
        for part in getattr(whole, "geoms", [whole]):
            part = shapely.simplify(part, 0.4)
            if part.area >= 10 and area.buffer(-30).contains(part):
                buildings.append(rounded(shapely.geometry.polygon.orient(part).exterior.coords[:-1]))
    # The same order every time, whatever order the files are read in.
    roads.sort(key=lambda r: r["line"])
    buildings.sort()
    with open(os.path.join(HERE, "settlement.json"), "w", encoding="utf-8") as f:
        json.dump({"licence": "ODbL 1.0. (c) OpenStreetMap contributors, Microsoft, Overture Maps Foundation",
                   "roads": roads, "buildings": buildings}, f, separators=(",", ":"))
    print(f"{len(roads)} roads and {len(buildings)} buildings")


if __name__ == "__main__":
    main()
