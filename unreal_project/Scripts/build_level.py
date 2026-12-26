"""Import Lustra's models and build the level /Game/Lustra/LustraWorld.

Runs inside the Unreal editor; "lustra.ps1 setup" starts it. Running it again
rebuilds the level from scratch. The layout comes from WORLD_SEED in
lustra/world/layout.py.
"""

import math
import os
import sys
import tempfile
import traceback

import unreal

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO_ROOT)

from lustra.world.glb import export_all  # noqa: E402
from lustra.world.layout import FLAME_ASSET, FLAME_HALF_WIDTH_M, biome_layout  # noqa: E402

CONTENT_DIR = "/Game/Lustra"
LEVEL_PATH = f"{CONTENT_DIR}/LustraWorld"
# lustra.ps1 looks for this file, because the editor's exit code says nothing
# about whether the script succeeded.
RESULT_FILE = os.path.join(unreal.Paths.convert_relative_path_to_full(unreal.Paths.project_saved_dir()),
                           "lustra_build_result.txt")

assets = unreal.EditorAssetLibrary


def import_meshes():
    """Import every model as /Game/Lustra/<asset name> and return {asset name: StaticMesh}."""
    glb_paths = export_all(os.path.join(REPO_ROOT, "assets_new"), tempfile.mkdtemp(prefix="lustra_glb_"))
    meshes = {}
    for name, glb_path in glb_paths.items():
        import_dir = f"{CONTENT_DIR}/Imported/{name}"
        for stale in (f"{CONTENT_DIR}/{name}", import_dir):
            if assets.does_asset_exist(stale):
                assets.delete_asset(stale)
            elif assets.does_directory_exist(stale):
                assets.delete_directory(stale)

        task = unreal.AssetImportTask()
        task.set_editor_property("filename", glb_path)
        task.set_editor_property("destination_path", import_dir)
        task.set_editor_property("automated", True)
        task.set_editor_property("replace_existing", True)
        task.set_editor_property("save", True)
        task.set_editor_property("async_", False)
        unreal.AssetToolsHelpers.get_asset_tools().import_asset_tasks([task])

        found = [
            path for path in assets.list_assets(import_dir, recursive=True)
            if isinstance(assets.load_asset(path), unreal.StaticMesh)
        ]
        if len(found) != 1:
            raise RuntimeError(f"Importing {name} gave {len(found)} static meshes, expected 1")
        # The plugin spawns objects by asset name, so the name has to be exact.
        path = f"{CONTENT_DIR}/{name}"
        if not assets.rename_asset(found[0], path):
            raise RuntimeError(f"Could not rename {found[0]} to {path}")
        mesh = assets.load_asset(path)
        # The plugin's segmentation camera has trouble with Nanite meshes.
        nanite = mesh.get_editor_property("nanite_settings")
        nanite.set_editor_property("enabled", False)
        mesh.set_editor_property("nanite_settings", nanite)
        assets.save_loaded_asset(mesh)
        meshes[name] = mesh
    return meshes


def check_scale(flame):
    """Catch a wrong unit or up axis on import before it skews every measurement."""
    box = flame.get_bounding_box()
    width, bottom, top = box.max.y - box.min.y, box.min.z, box.max.z
    if abs(width - 200 * FLAME_HALF_WIDTH_M) > 5 or abs(bottom) > 2 or abs(top - 84) > 5:
        raise RuntimeError(f"Flame imported with the wrong size: {width:.1f} cm wide, from {bottom:.1f} to {top:.1f} cm")


def build_level(meshes):
    levels = unreal.get_editor_subsystem(unreal.LevelEditorSubsystem)
    actors = unreal.get_editor_subsystem(unreal.EditorActorSubsystem)
    if assets.does_asset_exist(LEVEL_PATH):
        if not levels.load_level(LEVEL_PATH):
            raise RuntimeError(f"Could not open {LEVEL_PATH}")
        actors.destroy_actors([
            a for a in actors.get_all_level_actors() if not isinstance(a, (unreal.WorldSettings, unreal.Brush))
        ])
    elif not levels.new_level(LEVEL_PATH):
        raise RuntimeError(f"Could not create {LEVEL_PATH}")

    for index, item in enumerate(biome_layout()):
        east, north, up = item.position
        actor = actors.spawn_actor_from_object(
            meshes[item.asset],
            unreal.Vector(north * 100, east * 100, up * 100),
            unreal.Rotator(roll=0, pitch=0, yaw=-math.degrees(item.yaw_rad)),
        )
        actor.set_actor_scale3d(unreal.Vector(item.scale, item.scale, item.scale))
        actor.set_actor_label(f"{item.asset}_{index}")
        actor.set_folder_path("Ground" if item.asset in ("SM_LustraGrass", "SM_LustraDirt") else "Vegetation")

    # Ground beyond the detailed area, so the horizon isn't black.
    horizon = actors.spawn_actor_from_object(meshes["SM_LustraGrass"], unreal.Vector(0, 0, -30))
    horizon.set_actor_scale3d(unreal.Vector(1000, 1000, 1))
    horizon.set_actor_label("Horizon")

    def spawn(actor_class, height_cm=0, rotation=unreal.Rotator()):
        return actors.spawn_actor_from_class(actor_class, unreal.Vector(0, 0, height_cm), rotation)

    spawn(unreal.PlayerStart, 200)
    # The plugin can only spawn models that the level has already loaded.
    flame = actors.spawn_actor_from_object(meshes[FLAME_ASSET], unreal.Vector(0, 0, -10000))
    flame.set_actor_label("FlameAsset")
    flame.set_actor_hidden_in_game(True)
    sun = spawn(unreal.DirectionalLight, 1000, unreal.Rotator(roll=0, pitch=-50, yaw=30))
    sun.root_component.set_mobility(unreal.ComponentMobility.MOVABLE)
    sun.light_component.set_editor_property("atmosphere_sun_light", True)
    # Exposure is fixed (see DefaultEngine.ini); brighter sun clips the flames to white.
    sun.light_component.set_editor_property("intensity", 6.0)
    spawn(unreal.SkyAtmosphere)
    sky = spawn(unreal.SkyLight, 1000)
    sky.root_component.set_mobility(unreal.ComponentMobility.MOVABLE)
    sky.light_component.set_editor_property("real_time_capture", True)

    if not levels.save_current_level():
        raise RuntimeError(f"Could not save {LEVEL_PATH}")


def main():
    if os.path.exists(RESULT_FILE):
        os.remove(RESULT_FILE)
    try:
        meshes = import_meshes()
        check_scale(meshes[FLAME_ASSET])
        build_level(meshes)
        result = "OK"
    except Exception:
        result = traceback.format_exc()
        unreal.log_error(result)
    with open(RESULT_FILE, "w", encoding="utf-8") as f:
        f.write(result)
    # The editor closes by itself after -ExecutePythonScript; quitting here too crashes it.


main()
