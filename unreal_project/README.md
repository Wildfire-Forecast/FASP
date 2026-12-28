# Lustra in Unreal

The simulated world runs in Unreal Engine 5.8 with the
[Cosys-AirSim](https://github.com/Cosys-Lab/Cosys-AirSim) 4.0 plugin. The Python
pipeline connects to it and gets stereo images, true depth and fire segmentation.

## First-time setup (Windows)

1. Install Unreal Engine 5.8 from the Epic Games Launcher.
2. Install Python 3.
3. Put this repository in a short path outside OneDrive, such as `C:\Users\<you>\fasp`.
4. In PowerShell, in this folder:

   ```powershell
   powershell -ExecutionPolicy Bypass -File .\lustra.ps1 setup
   ```

This downloads the plugin (515 MB) into the project unless the engine already has
it, installs the Python packages into `.venv`, makes the models of the
[Izmir map](../izmir_map/README.md) and builds the level `Content/Lustra/LustraWorld`,
with about a million trees, shrubs and tufts of grass. It needs no administrator rights. If Unreal isn't in the launcher's install list, add
`-EngineDir "D:\UE_5.8"`.

## Running

```powershell
powershell -ExecutionPolicy Bypass -File .\lustra.ps1 check   # test the setup, save sample images
powershell -ExecutionPolicy Bypass -File .\lustra.ps1 run     # start Lustra
powershell -ExecutionPolicy Bypass -File .\lustra.ps1 build   # build the level again after a change
powershell -ExecutionPolicy Bypass -File .\lustra.ps1 forecast   # score the forecasts against the true fires
```

Without git, `lustra.ps1 update` fetches the latest code (add a branch name for
another branch than `main`).

Fires spread with the wind by default. `python main.py --help` lists the options
for wind, seed and fires that stay put. The true outlines are logged to
`captured_images/true_fire_outlines.jsonl`.

Both commands start the level when it isn't running. Lustra opens as a page in the web
browser, at http://127.0.0.1:8760/, and works without internet. Click the page before using
the keyboard. `python main.py -v` shows the separate debugging windows instead.

The fires burn for up to three simulated hours. At the default wind they are still
inside the map after an hour, so 15, 30 and 60 minute forecasts can be scored.

## Using another place

Change `ORIGIN_LAT` and `ORIGIN_LON` in `lustra/world/terrain.py`, check that the
addresses in `izmir_map/download.py` cover the new place, run it, then run
`lustra.ps1 build`. The plants look like those of the Aegean coast; to use others, change
`PLANTS` in `izmir_map/make_plant_models.py` and run it.

Lustra's x axis (east) is Unreal's Y, and its y axis (north) is Unreal's X.

## Changing the fires

| To change | Edit | Rebuild the level? |
|---|---|---|
| Where fires start | `FIRE_SPAWN_SPECS` in `lustra/accuracy/ground_truth.py` | No |
| How fast they spread and how long they burn | `_WIND_SHARE` and `_FLAMING_S` in `lustra/world/fires.py` | No |
| Shape of the flames and smoke | `flames` and `smoke` in `lustra/world/models.py` | Yes |
| Their colours, movement and transparency | `flame_material` and `smoke_material` in `unreal_project/Scripts/build_level.py` | Yes |
| Their pictures | `izmir_map/make_fire_textures.py`, then run it | Yes |

Run `lustra.ps1 check` afterwards. It compares the fire labels with the picture and
measures the speed with fires that have burned for up to an hour.

## Fire labels

The plugin's segmentation images leave out foliage, so they would call a fire
visible even when trees hide it. `lustra/sim/fire_mask.py` works out the label from
the flames' positions and Unreal's depth image instead. It draws each flame as it
was at the moment of the picture. That moment comes from a clock in the level, which
shows only in a strip at the left edge of the depth image and is cut off afterwards
(`lustra/sim/clock.py`). Smoke is not taken into account: a fire behind thick smoke
counts as visible.

## Training labels

`UnrealSim.label` labels a picture for training a model, with one layer per question
because a pixel can answer several (dry grass can be burnt, for example):

| Layer | Meaning |
|---|---|
| `flames` | Flames cover the pixel and thick smoke doesn't hide them |
| `smoke` | Smoke covers the pixel |
| `burnt` | The ground or plant behind any flames and smoke is burnt |
| `dry` | It is a dry bush, dry grass or ground covered in dry grass |
| `fuel` | It is `grass`, `shrub`, `pine`, `litter` (the forest floor), `bare` (soil, rock, dirt tracks), `built` (houses, paved roads) or `none` (sky) |

Ground takes its class from the 10 m land cover map, so its borders are blocky and
don't follow the soil you see exactly. Burnt ground comes in 16 m blocks, in the picture
as well as in the label. `lustra.ps1 check` draws all layers in `labels.jpg`, and burnt
ground without flames in `burnt.jpg`.

`burnt`, `dry` and `fuel` also describe what flames and smoke hide. Leave out the pixels
where `flames` or `smoke` is set when training on them, or the model learns to guess.

## Training pictures

    .\unreal_project\lustra.ps1 dataset -Pictures 2000

saves that many pictures with all label layers in `captured_images\training_set`.
If it is interrupted, or you want more pictures later, run it again and it goes on.
After changing the map, the fires or the labels, delete or rename the folder first,
because old and new pictures would otherwise mix.

- Each scene has its own fire (2 to 60 minutes old), wind and smoke. One in eight has no fire, and about one in eight looks at houses without a fire.
- Each picture has its own view (35 to 120 m above the ground, looking 25 to 88 degrees
  down), daytime sun and haze (one can see 1 to 20 km).
- `train`, `val` and `test` come from different parts of the map, at least 300 m apart.
  Distant hills in the background can still show another part.
- In the label pictures 255 means "leave this pixel out". `about.json` lists the fuel
  numbers, `index.csv` says how each picture was made, and `preview.jpg` shows a few.

`lustra/sim/dataset.py` has all these ranges at the top.

## How it fits together

| File | Role |
|---|---|
| `lustra/sim/unreal.py` | Moves the camera, fetches frames, spawns fires |
| `lustra/sim/frames.py` | Converts between Lustra's and the plugin's axes |
| `lustra/sim/config.py` | Camera setup, and the plugin's `settings.json` made from it |
| `lustra/sim/fire_mask.py` | Which pixels show fire |
| `lustra/sim/clock.py` | Reads Unreal's time from the depth image |
| `lustra/sim/smoke_mask.py` | How much smoke covers each pixel |
| `lustra/sim/labels.py` | Training labels |
| `lustra/sim/dataset.py` | Saves training pictures with labels |
| `lustra/world/terrain.py` | The ground: heights, cover, ray casting |
| `lustra/world/plants.py` | Where the trees, shrubs, grass and rocks stand |
| `lustra/world/models.py` | The models, built in code |
| `lustra/world/fires.py` | How the fires spread over the terrain, and their true outlines |
| `lustra/accuracy/ground_truth.py` | Where the fires start |
| `unreal_project/Scripts/build_level.py` | Builds the level inside the editor |
