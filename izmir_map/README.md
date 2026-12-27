# The Izmir map

A 4 x 4 km pine forest south of Buca, Izmir. The simulator's (0, 0, 0) is the ground at 38.3414 N, 27.1911 E.

| File | What it is | Source and licence |
|---|---|---|
| `elevation_dm.png`, `far_elevation_dm.png` | Height above sea level, decimetres | Copernicus DEM GLO-30. © DLR e.V. 2010-2014 and © Airbus Defence and Space GmbH 2014-2018, provided under COPERNICUS by the European Union and ESA; all rights reserved |
| `canopy_dm.png` | Tree height, decimetres | [Meta and World Resources Institute canopy height maps](https://registry.opendata.aws/dataforgood-fb-forests/), CC BY 4.0 |
| `cover.png` | Ground cover classes | [ESA WorldCover 2021 v200](https://esa-worldcover.org), CC BY 4.0. Contains modified Copernicus Sentinel data (2021) |
| `photo.png`, `far_photo.jpg` | Satellite colour, 16 August 2018 | Contains modified Copernicus Sentinel data (2018) |
| `settlement.json` | Centre lines of roads, outlines of buildings | [Overture Maps](https://overturemaps.org), release 2026-12-16. © OpenStreetMap contributors and Microsoft, [ODbL 1.0](https://opendatacommons.org/licenses/odbl/1-0/): this file stays under that licence |
| `plants/Pine*` | Pines with the look of Turkish red pine | Modelled by `make_pines.py`; same licence as the repository |
| Rest of `plants/`, `pine_bark.jpg`, `ground_*.jpg`, `road_paved.jpg`, `roof_*.jpg`, `wall.jpg` | Scanned shrubs, grass, boulder, fallen trunk, ground, roofs and walls | [Poly Haven](https://polyhaven.com), CC0 (free for any use): `pine_tree_01` (bark), `searsia_lucida`, `searsia_burchellii`, `wild_rooibos_bush`, `grass_medium_02`, `namaqualand_boulder_03`, `dead_tree_trunk_02`, `forrest_ground_03`, `withered_grass`, `dry_ground_rocks`, `asphalt_04`, `clay_roof_tiles_03`, `corrugated_iron_02`, `concrete_wall_008`, `plastered_wall`. Made lighter and recoloured by `make_plant_models.py` |
| `flame.png` | Four looping flames, 64 frames each | Simulated by `make_fire_textures.py` (about half an hour); same licence as the repository |
| `smoke.png` | Smoke puffs | Drawn by `make_fire_textures.py`; same licence as the repository |
| `map_photo_*.jpg` | Bird's-eye photo behind the app's map, 0.5 m per pixel | `photo.png`, sharpened with the level's own trees and shadows by `make_map_photo.py`. Contains modified Copernicus Sentinel data (2018) |

`python izmir_map/download.py` and `download_settlement.py` make the map data again, for example after moving the
origin in `lustra/world/terrain.py`. Then run `python izmir_map/make_map_photo.py`,
also after changing the plants.

## What is real and what isn't

- **Real:** the hills, where roads and buildings are, where forest, scrub, open ground and tracks are, and how tall the trees are.
- **Approximate:** the elevation data has one point per 30 m and includes part of the tree
  canopy. We subtract 60 % of the smoothed tree height, which is an estimate, not a fitted value.
- **Look-alikes:** the plants are real scanned ones, but not the species that grow there. The pines are
  drawn to look like Turkish red pine, and African shrubs stand in for maquis, recoloured to match.
- **Made up:** each tree's exact position, and everything smaller than about 4 m.
- **Guessed:** how high the buildings are, their roofs and colours, which roads without that information are paved,
  and how wide roads are.
- **Left out:** power lines, cars and fences. The roads follow the ground, without cuttings.
- **Old on purpose:** the forest is as it was in 2018-2019. By August 2024 satellite images show a
  large part south of the origin cleared or burnt.
