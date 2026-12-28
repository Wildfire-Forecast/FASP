"""The training pictures and labels, made with tests/fake_unreal.py."""

import csv

import cv2
import numpy as np
import pytest

from lustra.sim import dataset
from lustra.sim.check import FUEL_BGR
from lustra.sim.dataset import AREAS, IGNORE, Recorder, draw_preview, flames_seen, in_area, label_images, make_scene, pick_sun
from lustra.sim.labels import FUELS, Labels
from lustra.sim.unreal import LEVEL_VISIBILITY_M
from lustra.world.terrain import flat, load_izmir
from tests.test_unreal_sim import sim, start_unreal  # noqa: F401


def test_scenes_repeat_and_stay_in_their_area():
    terrain = load_izmir()
    for number in (0, 1, 4):
        spec = make_scene(number, terrain, seed=4)
        assert in_area(spec.split, *spec.focus_xy)
        assert spec.scene.flames
    assert spec == make_scene(4, terrain, seed=4)
    assert not make_scene(3, terrain, seed=4).scene.flames
    houses = make_scene(2, terrain, seed=4)
    assert not houses.scene.flames and terrain.settlement.on_building(*np.array([houses.focus_xy]).T, 5.0).all()


def test_areas_do_not_touch():
    boxes = list(AREAS.values())
    for i, a in enumerate(boxes):
        for b in boxes[i + 1:]:
            assert max(b[0] - a[1], a[0] - b[1], b[2] - a[3], a[2] - b[3]) >= 300


def test_sun_stands_where_it_can_in_izmir():
    rng = np.random.default_rng(0)
    suns = np.array([pick_sun(rng) for _ in range(300)])
    assert 25 <= suns[:, 0].min() and 70 < suns[:, 0].max() <= 75.1
    high = suns[suns[:, 0] > 60]
    assert ((high[:, 1] > 90) & (high[:, 1] < 270)).all()  # at noon it is in the south


def test_hidden_ground_is_left_out():
    off, on = np.zeros((1, 4), bool), np.ones((1, 4), bool)
    flames, smoke, on_map = off.copy(), off.copy(), on.copy()
    flames[0, 0], smoke[0, 1], on_map[0, 2] = True, True, False
    images = label_images(Labels(flames, smoke, on, off, np.full((1, 4), 3, np.uint8)), on_map)
    assert images["fuel"].tolist() == [[IGNORE, IGNORE, IGNORE, 3]]
    assert images["burnt"].tolist() == [[IGNORE, IGNORE, IGNORE, 1]]
    assert images["flames"].tolist() == [[1, 0, 0, 0]]


def test_light_moves_sun_and_haze(sim):  # noqa: F811
    sim.set_light(90.0, 180.0, LEVEL_VISIBILITY_M / 4, ground_m=20.0)
    sun, haze = (sim.client.simGetObjectPose(sim._light_names[k]) for k in ("DirectionalLight", "ExponentialHeightFog"))
    assert sun.orientation.y_val == pytest.approx(-(0.5 ** 0.5))  # straight down
    assert sim.ground_down_m - haze.position.z_val == pytest.approx(20.0 + 100.0)


def test_records_and_goes_on(sim, tmp_path, monkeypatch):  # noqa: F811
    half = 2048.0
    ground = flat(half)
    line = np.arange(ground.cover.shape[0]) * ground.cell_m - half
    terrain = type(ground)(np.tile(0.15 * line, (len(line), 1)), ground.canopy_m, ground.cover, ground.cell_m)
    monkeypatch.setattr(dataset, "PICTURES_PER_SCENE", 2)
    monkeypatch.setattr(dataset.time, "sleep", lambda s: None)
    # Every plant of a whole map takes long to place, and isn't tested here.
    monkeypatch.setattr(dataset, "Labeller", FakeLabeller)
    # The stand-in's flames are plain cylinders, not the ones in the labels.
    monkeypatch.setattr(dataset, "MIN_FLAMES_SEEN", 0)
    out = str(tmp_path / "set")
    Recorder(sim, terrain, out, seed=0).record(2)
    Recorder(sim, terrain, out, seed=0).record(5)
    with open(tmp_path / "set/index.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    assert [int(r["picture"]) for r in rows] == [0, 1, 2, 3, 4]
    assert [r["split"] for r in rows] == ["train", "train", "val", "val", "test"]
    for layer in ("flames", "smoke", "burnt", "dry", "fuel"):
        assert cv2.imread(f"{out}/labels/{layer}/val/000003.png", cv2.IMREAD_UNCHANGED).shape == (320, 320)
    assert draw_preview(out)
    assert len(FUEL_BGR) == len(FUELS)
    with pytest.raises(SystemExit):
        Recorder(sim, terrain, out, seed=1).prepare()


def test_notices_flames_missing_from_the_picture():
    empty = np.zeros((100, 100), bool)
    labels = Labels(~empty, empty, empty, empty, empty.astype(np.uint8))
    picture = np.full((100, 100, 3), 60, np.uint8)
    assert flames_seen(labels, picture) == 0
    picture[:50] = (20, 140, 250)
    assert flames_seen(labels, picture) == pytest.approx(0.5)
    assert flames_seen(Labels(empty, empty, empty, empty, labels.fuel), picture) == 1


class FakeLabeller:
    def __init__(self, terrain):
        pass

    points = staticmethod(dataset.Labeller.points)

    def label(self, frame, *_):
        empty = np.zeros(frame.left_depth_m.shape, bool)
        return Labels(frame.left_fire_ids >= 0, empty, empty, empty, empty.astype(np.uint8))
