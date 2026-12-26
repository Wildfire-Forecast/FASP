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
from lustra.sim.config import airsim_settings
from lustra.vision.camera import get_parallel_stereo_views
from lustra.vision.stereo import StereoProcessor
from lustra.world.fires import SpreadingFires, StaticFires, Wind
from lustra.world.glb import export_all, load_models
from lustra.world.layout import FLAME_ASSET, FLAME_HALF_WIDTH_M, Flame, biome_layout, dry_ground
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


def fire_points(sim, frame, fire_id, eye, target):
    left_eye, _, left_target, _ = get_parallel_stereo_views(eye, target, UP, CAMERA.baseline_m)
    return world_points(frame.left_depth_m, CAMERA, left_eye, left_target)[frame.left_fire_ids == fire_id]


def test_finds_the_ground_below_the_player_start(sim):
    assert sim.ground_down_m == pytest.approx(2.0, abs=0.01)


# Looking north, east, south-west and up a diagonal: a swapped or mirrored axis fails at least one.
@pytest.mark.parametrize("eye", [(30, -20, 15), (0, 10, 15), (60, 40, 15), (10, -15, 25)])
def test_a_fire_appears_where_it_was_placed(sim, eye):
    fire_xy = np.array([30.0, 10.0])
    fire_id = sim.add_flames(0, [Flame((*fire_xy, 0.0), 0.3, 6.0)])
    eye, target = np.array(eye, dtype=float), np.array([*fire_xy, 2.0])
    frame = sim.capture(eye, target)

    points = fire_points(sim, frame, fire_id, eye, target)
    assert len(points) > 100
    assert np.hypot(*(points[:, :2] - fire_xy).T).max() < 6.0 * 0.31 + 0.05
    assert points[:, 2].min() > -0.05
    # The rest of the lower half of the image is ground at z = 0.
    left_eye, _, left_target, _ = get_parallel_stereo_views(eye, target, UP, CAMERA.baseline_m)
    ground = world_points(frame.left_depth_m, CAMERA, left_eye, left_target)[200:][frame.left_fire_ids[200:] == -1]
    assert np.abs(ground[:, 2]).max() < 0.01


def test_images_are_bgr_and_sky_has_no_depth(sim):
    sim.add_flames(0, [Flame((20.0, 0.0, 0.0), 0.0, 8.0)])
    frame = sim.capture((0.0, 0.0, 3.0), (20.0, 0.0, 3.0))
    blue, _, red = frame.left_bgr[frame.left_fire_ids >= 0].mean(axis=0)
    assert red > 200 and blue < 10
    assert np.isinf(frame.left_depth_m[0]).all()


def test_stereo_depth_matches_true_depth(sim):
    sim.add_flames(0, [Flame((0.0, 25.0, 0.0), 0.0, 10.0)])
    frame = sim.capture((0.0, 0.0, 12.0), (0.0, 25.0, 0.0))
    focal = CAMERA.width / 2 / np.tan(np.deg2rad(CAMERA.fov_deg) / 2)
    _, depth, valid_ratio, _, _ = StereoProcessor(focal, CAMERA.baseline_m).compute_depth_and_visuals(
        frame.left_bgr, frame.right_bgr)
    error = np.abs(depth - frame.left_depth_m)[:, 64:]
    assert valid_ratio > 0.4
    assert np.nanmedian(error) < 1.0


@pytest.mark.parametrize("first_index, other_index", [(1, 10), (0, 5)])
def test_fires_keep_separate_ids_as_they_grow(sim, first_index, other_index):
    first = sim.add_flames(first_index, [Flame((-5.0, 30.0, 0.0), 0.0, 5.0)])
    other = sim.add_flames(other_index, [Flame((5.0, 30.0, 0.0), 0.0, 5.0)])
    before = sim.capture((0.0, 0.0, 15.0), (0.0, 30.0, 0.0)).left_fire_ids
    assert sim.add_flames(first_index, [Flame((-9.0, 30.0, 0.0), 0.0, 5.0)]) == first
    after = sim.capture((0.0, 0.0, 15.0), (0.0, 30.0, 0.0)).left_fire_ids
    assert (after == first).sum() > 1.5 * (before == first).sum()
    assert (after == other).sum() == (before == other).sum() > 0


def test_reconnecting_removes_fires_from_an_earlier_run(start_unreal):
    port = start_unreal()
    crashed = UnrealSim(CAMERA, port=port)
    crashed.connect()
    crashed.add_flames(0, [Flame((0.0, 30.0, 0.0), 0.0, 5.0)])

    sim = UnrealSim(CAMERA, port=port)
    sim.connect()
    fire_id = sim.add_flames(0, [Flame((50.0, 0.0, 0.0), 0.0, 5.0)])
    assert not (sim.capture((0.0, 0.0, 15.0), (0.0, 30.0, 0.0)).left_fire_ids == fire_id).any()


def test_rejects_a_level_with_other_camera_settings(start_unreal):
    with pytest.raises(SimulatorError, match="camera is at"):
        UnrealSim(CAMERA, port=start_unreal(replace(CAMERA, baseline_m=0.5))).connect()
    with pytest.raises(SimulatorError, match="expected 320x320"):
        UnrealSim(CAMERA, port=start_unreal(replace(CAMERA, width=200, height=200))).connect()


def test_says_so_when_unreal_is_not_running():
    with pytest.raises(SimulatorError, match="No simulator"):
        UnrealSim(CAMERA, port=1).connect()


def test_spreading_fires_grow_downwind():
    fires = SpreadingFires(FIRE_SPAWN_SPECS[2:], Wind(4.0, from_deg=270.0))  # wind from the west
    truths = [fires.truth(t)[0] for t in (0, 30, 60, 90)]
    assert all(a.area_m2 < b.area_m2 for a, b in zip(truths, truths[1:]))
    x, y = np.array([p for ring in truths[-1].outlines for p in ring]).T
    start_x, start_y = FIRE_SPAWN_SPECS[2].center_xy
    assert x.max() - start_x > 2 * (start_x - x.min())
    head_speed = (x.max() - start_x - 4.0) / 90.0
    assert 0.2 * fires.head_speed_ms < head_speed <= 1.4 * fires.head_speed_ms


def test_true_outline_encloses_the_burned_area_and_the_flames():
    import cv2

    fires = SpreadingFires(FIRE_SPAWN_SPECS[:1], Wind(4.0, from_deg=200.0))
    flames = fires.new_flames(30)[0] + fires.new_flames(60)[0]
    assert fires.new_flames(60) == [[]]
    truth = fires.truth(60)[0]
    rings = [np.array(ring, dtype=np.float32) for ring in truth.outlines]
    assert sum(cv2.contourArea(r) for r in rings) == pytest.approx(truth.area_m2, rel=0.1)
    assert all(any(cv2.pointPolygonTest(r, f.position[:2], False) >= 0 for r in rings) for f in flames)


def test_fires_that_meet_do_not_overlap():
    fires = SpreadingFires(FIRE_SPAWN_SPECS, Wind(8.0, from_deg=270.0))
    everything = fires.truth(1e6)
    assert sum(t.area_m2 for t in everything) == pytest.approx((fires._cells_per_side * 2.0) ** 2)


def test_static_flames_stay_inside_the_true_radius():
    fires = StaticFires(FIRE_SPAWN_SPECS)
    flames_by_fire = fires.new_flames(0)
    assert fires.new_flames(100) == [[], [], []]
    for spec, flames in zip(FIRE_SPAWN_SPECS, flames_by_fire):
        assert len(flames) == spec.flame_count
        for flame in flames:
            assert np.hypot(*(np.array(flame.position[:2]) - spec.center_xy)) + flame.scale * 0.31 <= spec.radius_m


def test_world_is_repeatable_and_its_dry_patches_match():
    layout = biome_layout()
    assert layout == biome_layout() != biome_layout(seed=1)
    is_dry = dry_ground()
    ground = {p.position[:2]: p.asset for p in layout if p.asset in ("SM_LustraGrass", "SM_LustraDirt")}
    assert len(ground) == 2500
    assert all((asset == "SM_LustraDirt") == is_dry(x + 1.5, y - 1.5) for (x, y), asset in ground.items())
    assert {p.asset for p in layout} <= set(load_models(str(ROOT / "assets_new")))


def test_models_export_upright_centred_and_in_metres(tmp_path):
    paths = export_all(str(ROOT / "assets_new"), str(tmp_path))
    data = Path(paths[FLAME_ASSET]).read_bytes()
    magic, _, length = struct.unpack_from("<4sII", data)
    assert magic == b"glTF" and length == len(data)
    json_length, = struct.unpack_from("<I", data, 12)
    gltf = json.loads(data[20:20 + json_length])
    position = gltf["accessors"][gltf["meshes"][0]["primitives"][0]["attributes"]["POSITION"]]
    # glTF is y-up, and its z axis holds Lustra's x (see glb._to_gltf_axes).
    assert position["min"][1] == pytest.approx(0.0, abs=0.01)
    assert position["max"][1] == pytest.approx(0.84, abs=0.01)
    assert position["max"][2] == pytest.approx(FLAME_HALF_WIDTH_M, abs=0.01)
    assert position["min"][2] == pytest.approx(-FLAME_HALF_WIDTH_M, abs=0.01)


def test_view_for_spread_reaches_past_the_map_decay_cap():
    from lustra.app import LustraApp

    app = object.__new__(LustraApp)
    app.width = app.height = 640
    app.fx = app.fy = app.cx = app.cy = 320.0
    app.current_left_eye, app.current_left_target = np.array([0.0, 0.0, 60.0]), np.array([0.0, 20.0, 0.0])
    app.cam_up = UP
    for height, reach in ((60.0, 100.0), (18.0, 45.0)):
        app.drone_height_m = height
        decay, _ = app.compute_camera_footprint()
        view, _ = app.compute_camera_footprint(max_range_m=np.inf)
        assert max(np.hypot(*p) for p in decay) <= 45.01
        assert max(np.hypot(*p) for p in view) >= reach - 0.01
