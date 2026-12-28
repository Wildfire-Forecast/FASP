"""The simulator connection, tested against tests/fake_unreal.py."""

import json
import socket
import struct
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from lustra.sim import SimulatorError, StereoCameraConfig, UnrealSim
from lustra.sim.check import world_points
from lustra.sim.clock import read_clock
from lustra.sim.config import airsim_settings
from lustra.vision.camera import get_parallel_stereo_views
from lustra.vision.stereo import StereoProcessor
from lustra.sim.fire_mask import fire_ids
from lustra.sim.labels import FUELS, Labeller, scorch
from lustra.sim.smoke_mask import visible_smoke
from lustra.world.fires import BurningScene, Fires, FlameBlock, ScorchBlock, Wind, slope_factor
from lustra.world.glb import build_glb
from lustra.world.layout import FLAME_FRAMES
from lustra.world.models import all_models, flame_frames_per_s, houses, plant
from lustra.world.plants import place_plants
from lustra.world.terrain import BUILT, FOREST, GRASS, Terrain, flat, load_izmir
from lustra.accuracy.ground_truth import FIRE_SPAWN_SPECS

ROOT = Path(__file__).resolve().parent.parent
CAMERA = StereoCameraConfig(width=320, height=320)
UP = np.array([0.0, 0.0, 1.0])


@pytest.fixture
def start_unreal(tmp_path):
    processes = []

    def start(camera=CAMERA):
        settings = tmp_path / "settings.json"
        settings.write_text(json.dumps(airsim_settings(camera)), encoding="ascii")
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        processes.append(subprocess.Popen([sys.executable, str(ROOT / "tests/fake_unreal.py"), str(port), str(settings)]))
        for _ in range(200):
            with socket.socket() as s:
                if s.connect_ex(("127.0.0.1", port)) == 0:
                    return port
            time.sleep(0.05)
        raise RuntimeError("The fake simulator did not start")

    yield start
    for process in processes:
        process.kill()
        process.wait()


@pytest.fixture
def sim(start_unreal):
    sim = UnrealSim(CAMERA, port=start_unreal())
    sim.connect()
    return sim


def scene(*blocks):
    return BurningScene({(0, i): block for i, block in enumerate(blocks)}, {}, {})


def hillside():
    """The fake level's ground: 0.15 m higher for every metre east."""
    ground = flat()
    line = np.arange(ground.cover.shape[0]) * ground.cell_m - ground.half_size_m
    return Terrain(np.tile(0.15 * line, (len(line), 1)), ground.canopy_m, ground.cover, ground.cell_m)


def looks_like_fire(bgr):
    return (bgr[..., 2] > 245) & (bgr[..., 0] < 5)


def test_finds_the_ground_below_the_player_start(sim):
    assert sim.ground_down_m == pytest.approx(2.0, abs=0.05)


# Looking north, east, south-west and up a diagonal: a swapped or mirrored axis fails at least one.
@pytest.mark.parametrize("eye", [(30, -30, 25), (-10, 10, 25), (70, 50, 30), (0, -25, 35)])
def test_a_fire_appears_where_it_was_placed(sim, eye):
    ground = hillside()
    sim.show(scene(FlameBlock(2, (30.0, 10.0, ground.height(30.0, 10.0)), 0.3, 8.0)))
    eye, target = np.array(eye, dtype=float), np.array([30.0, 10.0, 6.0])
    frame = sim.capture(eye, target)
    seen, labelled = looks_like_fire(frame.left_bgr), frame.left_fire_ids == 2
    assert seen.sum() > 500
    # The fake flame is a cylinder and the label a picture of flames, so they only roughly agree.
    assert (seen & labelled).sum() > 0.6 * labelled.sum()
    assert (seen & labelled).sum() > 0.35 * seen.sum()
    assert set(np.unique(frame.left_fire_ids)) == {-1, 2}

    left_eye, _, left_target, _ = get_parallel_stereo_views(eye, target, UP, CAMERA.baseline_m)
    points = world_points(frame.left_depth_m, CAMERA, left_eye, left_target)[240:]
    assert np.abs(points[..., 2] - ground.height(points[..., 0], points[..., 1])).max() < 0.05


def test_the_labels_show_the_flames_of_that_moment(sim):
    sim.show(scene(FlameBlock(0, (0.0, 40.0, 6.0), 0.0, 10.0)))
    frame = sim.capture((0.0, 0.0, 20.0), (0.0, 40.0, 10.0))
    assert frame.time_s == pytest.approx(1234.5678, abs=1e-3)
    assert read_clock(np.full((320, 8), 30.0)) is None

    block, eye, target = FlameBlock(0, (0.0, 50.0, 0.0), 0.0, 10.0), np.array([0.0, 0.0, 5.0]), np.array([0.0, 50.0, 5.0])

    def label(time_s):
        return fire_ids([block], np.full((320, 320), 400.0, np.float32), eye, target, UP, 277.0, time_s) == 0

    now, loop_s = label(100.0), FLAME_FRAMES / flame_frames_per_s(10.0)
    changed = [(label(100.0 + s) ^ now).sum() / now.sum() for s in (0.01, 1.0, loop_s)]
    assert changed[0] < 0.1 < changed[1] and changed[2] < 0.02


def test_label_layers_say_what_is_there():
    ground = load_izmir()
    labeller = Labeller(ground)
    plants = place_plants(ground)
    for name, height_m, expected in (("PineTall0", 4.0, ("pine", False)), ("Shrub1", 0.8, ("shrub", False)),
                                     ("DryBush", 0.4, ("shrub", True))):
        points = plants[f"SM_Lustra{name}"].positions[::500] + [0, 0, height_m]
        fuel, dry = labeller.surface(points)
        assert (fuel == FUELS.index(expected[0])).mean() > 0.75, name
        assert (dry == expected[1]).mean() > 0.75, name
    x, y = np.random.default_rng(0).uniform(-2000, 2000, (2, 5000))
    wild = ~(ground.settlement.on_road(x, y, True) | ground.settlement.on_road(x, y, False))
    x, y = x[wild], y[wild]
    fuel, dry = labeller.surface(np.column_stack([x, y, ground.height(x, y)]))
    assert (dry == (ground.cover_at(x, y) == GRASS)).all()
    assert ((fuel == FUELS.index("litter")) == (ground.cover_at(x, y) == FOREST)).all()

    settlement = ground.settlement
    roofs = np.array([[*b.corners.mean(axis=0), ground.height(*b.corners.mean(axis=0)) + b.height_m] for b in settlement.buildings if b.roof != "flat"])
    assert (labeller.surface(roofs)[0] == FUELS.index("built")).all()
    paved, dirt = settlement.paved_m > 0.3, (settlement.dirt_m > 0.3) & (settlement.paved_m < -0.3)
    for road, name in ((paved, "built"), (dirt, "bare")):
        row, col = (i[::97] for i in np.nonzero(road))
        x, y = col + 0.5 - settlement.half_size_m, row + 0.5 - settlement.half_size_m
        assert len(x) > 20
        assert (labeller.surface(np.column_stack([x, y, ground.height(x, y)]))[0] == FUELS.index(name)).all()

    burnt = scorch([ScorchBlock((8.0, 8.0, 0.0))], np.array([[8.0, 8, 0], [15.0, 8, 0], [30.0, 8, 0], [-5.0, 8, 0]]))
    assert burnt[0] > 0.85 and burnt[1] > 0.3 and (burnt[2:] == 0).all()


def test_smoke_drifts_with_the_wind_and_hides_behind_things():
    eye, target = np.array([0.0, -150.0, 60.0]), np.array([0.0, 0.0, 40.0])
    far, no_flames = np.full((320, 320), 400.0, np.float32), np.full((320, 320), np.inf, np.float32)

    def seen(depth, toward_rad):
        return visible_smoke([(0.0, 0.0, 0.0)], depth, no_flames, eye, target, UP, 277.0, 100.0, toward_rad)[0]

    east, west = seen(far, 0.0), seen(far, np.pi)
    columns = np.arange(320) - 159.5
    assert (east.sum(axis=0) * columns).sum() > 0 > (west.sum(axis=0) * columns).sum()
    assert east.max() > 0.3 and seen(np.full_like(far, 20.0), 0.0).max() < 0.01


def test_images_are_bgr_and_sky_has_no_depth(sim):
    sim.show(scene(FlameBlock(0, (30.0, 0.0, 4.5), 0.0, 10.0)))
    frame = sim.capture((-10.0, 0.0, 12.0), (30.0, 0.0, 12.0))
    assert looks_like_fire(frame.left_bgr).sum() > 100
    assert np.isinf(frame.left_depth_m[0]).all()


def test_stereo_depth_matches_true_depth(sim):
    frame = sim.capture((0.0, 0.0, 12.0), (0.0, 25.0, 0.0))
    focal = CAMERA.width / 2 / np.tan(np.deg2rad(CAMERA.fov_deg) / 2)
    _, depth, valid_ratio, _, _ = StereoProcessor(focal, CAMERA.baseline_m).compute_depth_and_visuals(
        frame.left_bgr, frame.right_bgr)
    error = np.abs(depth - frame.left_depth_m)[:, 64:]
    assert valid_ratio > 0.4
    assert np.nanmedian(error) < 1.0


def test_the_level_follows_the_burning_scene(sim):
    block = FlameBlock(0, (0.0, 30.0, 0.0), 0.0, 8.0)
    first = BurningScene({(1, 1): block, (1, 2): block}, {(0, 0): (0.0, 30.0, 0.0)}, {})
    sim.show(first)
    assert len(sim.client.simListSceneObjects("LustraFire_.*")) == 3
    sim.show(BurningScene({(1, 2): block}, {}, {(0, 0): ScorchBlock((0.0, 30.0, 0.0))}))
    left = sim.client.simListSceneObjects("LustraFire_.*")
    assert sorted(name.split("_")[1] for name in left) == ["flames", "scorched"]


def test_reconnecting_removes_fires_from_an_earlier_run(start_unreal):
    port = start_unreal()
    crashed = UnrealSim(CAMERA, port=port)
    crashed.connect()
    crashed.show(scene(FlameBlock(0, (0.0, 30.0, 0.0), 0.0, 8.0)))

    sim = UnrealSim(CAMERA, port=port)
    sim.connect()
    frame = sim.capture((0.0, 0.0, 15.0), (0.0, 30.0, 0.0))
    assert not looks_like_fire(frame.left_bgr).any()
    assert (frame.left_fire_ids == -1).all()


def test_flames_behind_something_are_not_labelled():
    eye, target = np.array([0.0, 0.0, 5.0]), np.array([0.0, 50.0, 5.0])
    block = FlameBlock(0, (0.0, 50.0, 0.0), 0.0, 10.0)
    open_view = np.full((320, 320), 400.0, np.float32)
    trees_in_front = open_view.copy()
    trees_in_front[:, :160] = 20.0
    free = fire_ids([block], open_view, eye, target, UP, 277.0) == 0
    half = fire_ids([block], trees_in_front, eye, target, UP, 277.0) == 0
    assert free[:, :160].sum() > 100 and half[:, :160].sum() == 0
    assert (half[:, 160:] == free[:, 160:]).all()


def test_rejects_a_level_with_other_camera_settings(start_unreal):
    with pytest.raises(SimulatorError, match="camera is at"):
        UnrealSim(CAMERA, port=start_unreal(replace(CAMERA, baseline_m=0.5))).connect()
    with pytest.raises(SimulatorError, match="expected 320x320"):
        UnrealSim(CAMERA, port=start_unreal(replace(CAMERA, width=200, height=200))).connect()


def test_says_so_when_unreal_is_not_running():
    with pytest.raises(SimulatorError, match="No simulator"):
        UnrealSim(CAMERA, port=1).connect()


def uniform_forest_hill(rise_to_north):
    ground = flat(400.0, cover=FOREST)
    line = np.arange(ground.cover.shape[0]) * ground.cell_m - ground.half_size_m
    return Terrain(np.tile(rise_to_north * line[:, None], (1, len(line))), ground.canopy_m + 10, ground.cover, ground.cell_m)


def test_slopes_change_the_speed_as_published():
    assert slope_factor(np.array([10.0, 20.0, 0.0])) == pytest.approx([2.0, 4.0, 1.0])
    assert slope_factor(np.array([-10.0, -20.0])) == pytest.approx([2 / 3, 4 / 7])


def test_spreading_fires_grow_downwind():
    fires = Fires.spreading(FIRE_SPAWN_SPECS[2:], flat(400.0, cover=FOREST), Wind(4.0, from_deg=270.0))
    truths = [fires.truth(t)[0] for t in (0, 200, 400, 600)]
    assert all(a.area_m2 < b.area_m2 for a, b in zip(truths, truths[1:]))
    x, y = np.array([p for ring in truths[-1].outlines for p in ring]).T
    start_x, start_y = FIRE_SPAWN_SPECS[2].center_xy
    assert x.max() - start_x > 2 * (start_x - x.min())
    # Forest: a tenth of the 10 m wind speed.
    assert (x.max() - start_x - 6.0) / 600.0 == pytest.approx(0.4, rel=0.25)


def test_fires_run_uphill_faster_than_downhill():
    ring = Fires.spreading(FIRE_SPAWN_SPECS[2:], uniform_forest_hill(0.2), Wind(1.0, from_deg=270.0)).truth(1200)[0].outlines
    y = np.array([p for r in ring for p in r])[:, 1] - FIRE_SPAWN_SPECS[2].center_xy[1]
    assert y.max() > 1.8 * -y.min()


def test_fires_keep_apart_and_their_flames_go_out():
    fires = Fires.spreading(FIRE_SPAWN_SPECS, flat(400.0, cover=GRASS), Wind(4.0, 270.0))
    truths = fires.truth(300)
    assert sum(t.area_m2 for t in truths) == (fires.arrival_s <= 300).sum() * 16.0
    burning = fires.scene(300, (0.0, 0.0), 1000.0, 1000.0)
    assert {b.fire_index for b in burning.flames.values()} <= {0, 1, 2}
    # Only the front burns; the ground behind it is black.
    assert 0 < len(burning.flames) * 64 < 0.6 * sum(t.area_m2 for t in truths)
    assert sum(b.yaw_rad == 0 for b in burning.scorched.values()) * 256 > 0.5 * sum(t.area_m2 for t in truths)
    near = fires.scene(300, (0.0, 0.0), 50.0, 50.0)
    assert set(near.flames) < set(burning.flames)


def test_static_fires_stay_put():
    fires = Fires.static(FIRE_SPAWN_SPECS, flat(400.0), Wind(4.0, 270.0))
    for spec, now, later in zip(FIRE_SPAWN_SPECS, fires.truth(0), fires.truth(5000)):
        assert now == later
        assert now.radius_m == pytest.approx(spec.radius_m, rel=0.1)
    assert fires.scene(0, (0, 0), 500, 500) == fires.scene(5000, (0, 0), 500, 500)


def test_grass_burns_in_one_joined_line_along_the_edge_of_the_fire():
    ground = flat(256.0, cover=GRASS)
    fires = Fires.spreading(FIRE_SPAWN_SPECS[:1], ground, Wind(2.0, 270.0))
    blocks = list(fires.scene(120.0, (0, 0), 500, 500).flames.values())
    assert len(blocks) > 10 and all(b.line_m is not None for b in blocks)
    along = np.array([[np.cos(b.yaw_rad), np.sin(b.yaw_rad)] for b in blocks]) * [[b.line_m / 2] for b in blocks]
    middle = np.array([b.position[:2] for b in blocks])
    ends = np.concatenate([middle - along, middle + along])
    gaps = np.linalg.norm(ends[:, None] - ends[None], axis=-1) + np.eye(len(ends)) * 99
    assert np.median(gaps.min(axis=1)) < 1e-6 and (gaps.min(axis=1) > 0.6).sum() == 0
    # The ground is black right up to the line and not beyond it.
    scene = fires.scene(120.0, (0, 0), 500, 500)
    cells = np.column_stack([a.ravel() for a in fires._centers()] + [np.zeros(fires.arrival_s.size)])
    black, reached = scorch(scene.scorched.values(), cells) >= 0.45, fires.arrival_s.ravel() <= 120.0
    assert (black & reached).sum() > 0.85 * (black | reached).sum()
    # The burnt side is the model's -y, and lies towards the inside.
    burnt_side = np.column_stack([along[:, 1], -along[:, 0]])
    assert (((middle.mean(axis=0) - middle) * burnt_side).sum(axis=1) > 0).mean() > 0.9


def test_houses_stand_on_the_ground_and_face_outwards():
    ground = load_izmir()
    for mesh in houses(ground):
        a, b, c = (mesh.positions[mesh.triangles[:, k]] for k in range(3))
        facing = np.cross(b - a, c - a)
        assert (np.linalg.norm(facing, axis=1) > 1e-6).all() and ((facing * mesh.normals[mesh.triangles[:, 0]]).sum(axis=1) > 0).all()
        if mesh.material.startswith("Roof"):
            assert mesh.normals[:, 2].max() > 0.5
        above = mesh.positions[:, 2] - ground.height(mesh.positions[:, 0], mesh.positions[:, 1])
        assert above.min() < 0 or mesh.material != "Wall"
        assert above.max() < 25


def test_the_same_seed_gives_the_same_fire():
    a, b, c = (Fires.spreading(FIRE_SPAWN_SPECS, flat(256.0), Wind(4.0, 270.0), seed) for seed in (1, 1, 2))
    assert (a.arrival_s == b.arrival_s).all() and not (a.arrival_s == c.arrival_s).all()


def test_a_fire_can_spread_for_long_inside_the_map():
    ground = load_izmir()
    fires = Fires.spreading(FIRE_SPAWN_SPECS, ground, Wind(4.0, 270.0))
    early, late = (sum(t.area_m2 for t in fires.truth(s)) for s in (1800, 3600))
    assert late > 1.5 * early
    ring = np.array([p for t in fires.truth(3000) for r in t.outlines for p in r])
    assert np.abs(ring).max() < ground.half_size_m - 50


def test_rays_meet_the_real_ground():
    ground = load_izmir()
    assert ground.height(0.0, 0.0) == pytest.approx(0.0, abs=1e-9)
    rng = np.random.default_rng(0)
    for _ in range(20):
        eye = np.array([*rng.uniform(-1500, 1500, 2), 0.0])
        eye[2] = ground.height(*eye[:2]) + 60.0
        hit = ground.intersect_ray(eye, np.array([*rng.normal(0, 1, 2), -0.7]))
        assert hit[2] == pytest.approx(ground.height(*hit[:2]), abs=0.01)
    assert ground.intersect_ray(eye, np.array([0.0, 0.0, 1.0])) is None


def test_plants_stand_on_the_ground_where_they_belong():
    ground = load_izmir()
    plants = place_plants(ground)
    for name, group in plants.items():
        x, y, z = group.positions.T
        assert np.abs(z - ground.height(x, y)).max() < 1e-6
        assert np.hypot(x, y).min() > 9.9
        cover = ground.cover_at(x, y)
        assert not (cover == BUILT).any()
        assert not (ground.settlement.on_road(x, y, True) | ground.settlement.on_road(x, y, False) | ground.settlement.on_building(x, y)).any()
        if "Pine" in name:
            assert (cover == FOREST).all()
            assert group.scales[:, 2].min() > 0.2 and group.scales[:, 2].max() < 2.2


def test_models_face_outwards_and_survive_the_trip_to_glb():
    ground = load_izmir()
    models = all_models(ground)
    tile = models["SM_LustraGround_3_3"][0]
    corners = tile.positions[tile.triangles]
    assert (np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])[:, 2] > 0).all()
    assert np.allclose(tile.positions[:, 2], ground.height(tile.positions[:, 0], tile.positions[:, 1]))

    tree = plant("PineTall0", 0)
    data = build_glb("Tree", tree)
    length = struct.unpack_from("<I", data, 12)[0]
    gltf = json.loads(data[20:20 + length])
    binary = data[28 + length:]
    for part, primitive in zip(tree, gltf["meshes"][0]["primitives"]):
        def read(accessor, dtype, width):
            a = gltf["accessors"][accessor]
            view = gltf["bufferViews"][a["bufferView"]]
            return np.frombuffer(binary, dtype, a["count"] * width, view["byteOffset"]).reshape(a["count"], width)

        # glTF's (x, y, z) is (north, up, east).
        north, up, east = read(primitive["attributes"]["POSITION"], "<f4", 3).T
        assert np.allclose(np.column_stack([east, north, up]), part.positions, atol=1e-4)
        assert gltf["accessors"][primitive["indices"]]["count"] == 3 * len(part.triangles)


def test_the_forecast_reads_the_slope_the_fire_burns_on():
    from lustra.world.terrain import ForecastTerrain
    sample = ForecastTerrain(uniform_forest_hill(0.2), lambda lon, lat: (lon, lat)).get(0.0, 0.0)
    assert sample.slope_deg == pytest.approx(np.degrees(np.arctan(0.2)))
    assert sample.aspect_deg == pytest.approx(180.0)  # rises to the north, so it faces south


def test_view_for_spread_reaches_past_the_map_decay_cap():
    from lustra.app import LustraApp

    app = object.__new__(LustraApp)
    app.terrain = flat(1000.0)
    app.width = app.height = 640
    app.fx = app.fy = app.cx = app.cy = 320.0
    app.current_left_eye, app.current_left_target = np.array([0.0, 0.0, 80.0]), np.array([0.0, 80.0, 0.0])
    app.cam_up = UP
    for height, reach in ((80.0, 190.0), (60.0, 150.0)):
        app.drone_height_m = height
        decay, _ = app.compute_camera_footprint()
        view, _ = app.compute_camera_footprint(max_range_m=np.inf)
        assert max(np.hypot(*p) for p in decay) <= 150.01
        assert max(np.hypot(*p) for p in view) >= reach - 0.01
