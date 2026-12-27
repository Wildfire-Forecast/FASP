"""The app's window: what the page can fetch and what it sends back."""

import json
import time
import urllib.error
import urllib.request

import numpy as np
import pytest

from lustra.dashboard import Dashboard, server


@pytest.fixture
def dashboard():
    dashboard = Dashboard(port=0)
    yield dashboard
    dashboard.close()


def get(dashboard, path, **headers):
    with urllib.request.urlopen(urllib.request.Request(dashboard.url + path, headers=headers), timeout=5) as answer:
        return answer.read()


def post(dashboard, message, content_type="application/json"):
    request = urllib.request.Request(dashboard.url + "input", json.dumps(message).encode(), {"Content-Type": content_type})
    urllib.request.urlopen(request, timeout=5).read()


def test_state_comes_with_its_own_picture(dashboard):
    dashboard.publish({"phase": "running", "x1": np.int64(3), "conf": np.float32(0.5)}, np.zeros((8, 8, 3), np.uint8))
    state = json.loads(get(dashboard, "state?after=0"))
    assert state["phase"] == "running" and state["has_picture"]
    assert state["x1"] == 3 and state["conf"] == 0.5  # the detector's numbers are numpy's
    assert get(dashboard, f"camera/{state['version']}.jpg").startswith(b"\xff\xd8")


def test_serves_the_page_and_the_map_but_no_other_files(dashboard):
    assert b"<title>Lustra</title>" in get(dashboard, "")
    assert get(dashboard, "map_photo_0_3.jpg").startswith(b"\xff\xd8")
    for path in ("map_photo_9_9.jpg", "../README.md", "photo.png", "camera/99.jpg"):
        with pytest.raises(urllib.error.HTTPError):
            get(dashboard, path)


def test_short_taps_count_once_and_held_keys_expire(dashboard, monkeypatch):
    monkeypatch.setattr(server, "HELD_KEY_EXPIRES_S", 0.3)
    post(dashboard, {"tapped": ["w", "?", 3], "held": ["w"]})
    assert dashboard.take_keys() == ["w"]
    assert dashboard.take_keys() == ["w"]
    time.sleep(0.35)
    assert dashboard.take_keys() == []
    post(dashboard, {"tapped": ["w"]})
    post(dashboard, {"tapped": ["w"], "held": []})
    assert dashboard.take_keys() == ["w", "w"]  # two quick taps are two steps
    post(dashboard, {"tapped": ["c"], "held": []})
    assert dashboard.take_keys() == ["c"] and dashboard.take_keys() == []


def test_clicks_stay_inside_the_picture(dashboard):
    post(dashboard, {"click": [0.25, 0.5]})
    assert dashboard.take_click() == (0.25, 0.5) and dashboard.take_click() is None
    post(dashboard, {"click": [1.0, 0.5]})
    assert dashboard.take_click() is None


def test_other_websites_cannot_read_or_steer(dashboard):
    with pytest.raises(urllib.error.HTTPError):
        get(dashboard, "state", Host="example.com")
    with pytest.raises(urllib.error.HTTPError):
        post(dashboard, {"tapped": ["q"]}, content_type="text/plain")
    assert dashboard.take_keys() == []
