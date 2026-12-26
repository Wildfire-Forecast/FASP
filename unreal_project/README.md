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
it, installs the Python packages into `.venv`, imports the models from
`assets_new` and builds the level `Content/Lustra/LustraWorld`. It needs no
administrator rights. If Unreal isn't in the launcher's install list, add
`-EngineDir "D:\UE_5.8"`.

## Running

```powershell
powershell -ExecutionPolicy Bypass -File .\lustra.ps1 check   # test the setup, save sample images
powershell -ExecutionPolicy Bypass -File .\lustra.ps1 run     # start Lustra
```

Fires spread with the wind by default. `python main.py --help` lists the options
for wind, seed and fires that stay put. The true outlines are logged to
`captured_images/true_fire_outlines.jsonl`.

Both commands start the level when it isn't running. Click the Lustra window before using
the keyboard controls.

## Using another level

Any level works if the project has the `SM_LustraFire` mesh in it and the level has:

- a Player Start with open ground below it, which becomes Lustra's (0, 0, 0)
- the game mode `AirSimGameMode` (the default in this project)

Lustra's x axis (east) is Unreal's Y, and its y axis (north) is Unreal's X.
Landscape and foliage actors work, but don't show up in segmentation images.

## How it fits together

| File | Role |
|---|---|
| `lustra/sim/unreal.py` | Moves the camera, fetches frames, spawns fires |
| `lustra/sim/frames.py` | Converts between Lustra's and the plugin's axes |
| `lustra/sim/config.py` | Camera setup, and the plugin's `settings.json` made from it |
| `lustra/world/layout.py` | Seeded positions of ground, vegetation and flames |
| `lustra/world/fires.py` | How the fires spread, and their true outlines |
| `lustra/accuracy/ground_truth.py` | Where the fires start |
| `unreal_project/Scripts/build_level.py` | Builds the level inside the editor |
