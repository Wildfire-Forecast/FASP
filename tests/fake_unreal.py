"""Stand-in for an Unreal level running Cosys-AirSim, for tests without Unreal.

Speaks the plugin's network protocol and ray-traces a speckled hillside, rising to
the east, with each block of flames as a glowing upright cylinder. It is written from the plugin's documentation (north-east-down
axes, image formats) and shares no code with lustra, so a
mistake in lustra's conversions shows up as a mismatch.

    python tests/fake_unreal.py PORT SETTINGS_JSON
"""

import json
import re
import struct
import sys

import msgpackrpc
import numpy as np

GROUND_DOWN_M = 2.0  # the Player Start floats 2 m above the ground
RISE_TO_EAST = 0.15
MODEL_NAME = r"SM_LustraSmoke|SM_LustraFlame(?:Line)?(\d+)cm"
SKY_DEPTH_M = 65504.0
SCENE, DEPTH_PLANAR = 0, 1
TIME_S = 1234.5678


def rotation(q):
    w, x, y, z = q["w_val"], q["x_val"], q["y_val"], q["z_val"]
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])


def xyz(v):
    return np.array([v["x_val"], v["y_val"], v["z_val"]])


class FakeUnreal:
    def __init__(self, settings):
        self.captured = set()
        (self.vehicle, vehicle_settings), = settings["Vehicles"].items()
        self.cameras = vehicle_settings["Cameras"]
        self.objects = {}  # name -> (asset, foot, height)
        self.light = {"DirectionalLight_1": None, "ExponentialHeightFog_1": None}  # name -> pose
        self.position, self.rotation = np.zeros(3), np.eye(3)
        self.speckle = np.random.default_rng(0).integers(40, 160, (512, 512), dtype=np.uint8)

    def ping(self):
        return True

    def getServerVersion(self):
        return 4

    def getMinRequiredClientVersion(self):
        return 4

    def simListSceneObjects(self, pattern):
        return [name for name in (*self.objects, *self.light) if re.fullmatch(pattern, name)]

    def simDestroyObject(self, name):
        return self.objects.pop(name, None) is not None

    def simSetObjectPose(self, name, pose, teleport):
        assert name in self.light
        self.light[name] = pose
        return True

    def simGetObjectPose(self, name, ned):
        return self.light[name]

    def simSpawnObject(self, name, asset, pose, scale, physics, is_blueprint):
        if is_blueprint != (asset == "BP_LustraScorch") or not (is_blueprint or re.fullmatch(MODEL_NAME, asset)):
            return ""
        while name in self.objects:
            name += "_1"
        flame = re.fullmatch(r"SM_LustraFlame(?:Line)?(\d+)cm", asset)
        height = scale["z_val"] * (int(flame[1]) / 100 if flame else 1)
        self.objects[name] = (asset, xyz(pose["position"]), height)
        return name

    def simSetVehiclePose(self, pose, ignore_collision, vehicle):
        assert vehicle == self.vehicle
        self.position, self.rotation = xyz(pose["position"]), rotation(pose["orientation"])

    def simGetImages(self, requests, vehicle):
        assert vehicle == self.vehicle
        rendered = {}
        responses = []
        for request in requests:
            name, image_type = request["camera_name"], request["image_type"]
            if (name, image_type) not in rendered:
                rendered[name, image_type] = self.render(self.cameras[name], image_type)
            position, images = rendered[name, image_type]
            image = images[image_type]
            # Like the real plugin, whose first image per camera and type is garbage.
            if (name, image_type) not in self.captured:
                self.captured.add((name, image_type))
                image = np.full_like(image, 0.5)
            as_float = request["pixels_as_float"]
            responses.append({
                "image_data_uint8": b"" if as_float else image.astype(np.uint8).tobytes(),
                "image_data_float": image.ravel().tolist() if as_float else [],
                "camera_position": dict(zip(("x_val", "y_val", "z_val"), position.tolist())),
                "camera_orientation": {"w_val": 1.0, "x_val": 0.0, "y_val": 0.0, "z_val": 0.0},
                "time_stamp": 0, "message": "", "pixels_as_float": as_float, "compress": False,
                "width": image.shape[1], "height": image.shape[0], "image_type": image_type, "annotation_name": "",
            })
        return responses

    def render(self, camera, image_type):
        capture = camera["CaptureSettings"][image_type]
        width, height = capture["Width"], capture["Height"]
        focal = width / 2.0 / np.tan(np.deg2rad(capture["FOV_Degrees"]) / 2.0)
        # Camera axes: x forward, y right, z down.
        eye = self.position + self.rotation @ np.array([camera["X"], camera["Y"], camera["Z"]])
        v, u = np.mgrid[0:height, 0:width] + 0.5
        rays = np.stack([np.ones_like(u), (u - width / 2) / focal, (v - height / 2) / focal], axis=-1) @ self.rotation.T

        # With the forward component at 1, the ray parameter is the planar depth.
        with np.errstate(divide="ignore", invalid="ignore"):
            # Ground: down = GROUND_DOWN_M - RISE_TO_EAST * east
            depth = (GROUND_DOWN_M - RISE_TO_EAST * eye[1] - eye[2]) / (rays[..., 2] + RISE_TO_EAST * rays[..., 1])
        depth[~((rays[..., 2] + RISE_TO_EAST * rays[..., 1] > 0) & (depth > 0) & (depth < 5000))] = SKY_DEPTH_M
        ground = np.floor((eye + rays * depth[..., None])[..., :2] / 0.25).astype(np.int64) % 512
        grey = self.speckle[ground[..., 0], ground[..., 1]]
        scene = np.stack([grey, grey, grey // 2], axis=-1)
        scene[depth == SKY_DEPTH_M] = (120, 170, 250)

        # Flames are see-through, so like in Unreal they are missing from the depth image.
        nearest = depth.copy()
        for asset, foot, height in self.objects.values():
            if "Flame" not in asset:
                continue
            offset = foot[:2] - eye[:2]
            a = (rays[..., :2] ** 2).sum(-1)
            b = rays[..., :2] @ offset
            root = b * b - a * (offset @ offset - 4.0 ** 2)
            hit = np.where(root > 0, (b - np.sqrt(np.maximum(root, 0))) / a, np.inf)
            above = foot[2] - (eye[2] + hit * rays[..., 2])
            shown = (hit > 0) & (hit < nearest) & (above > 0) & (above < height)
            nearest[shown] = hit[shown]
            surface = np.floor((eye + rays * np.where(shown, hit, 0)[..., None] - foot) / 0.2).astype(np.int64) % 512
            shade = self.speckle[surface[..., 0], surface[..., 2]]
            scene = np.where(shown[..., None], np.stack([np.full_like(shade, 250), shade, np.zeros_like(shade)], -1), scene)
        if image_type == DEPTH_PLANAR:
            # The level's clock: 35 cells from top to bottom, near for 1 and further away for 0.
            bits = format(struct.unpack(">I", struct.pack(">f", TIME_S))[0], "032b")
            cells = "1" + bits + str(bits.count("1") % 2) + "0"
            for i, cell in enumerate(cells):
                depth[i * len(depth) // 35:(i + 1) * len(depth) // 35, :8] = 0.4 if cell == "1" else 0.8
        return eye, {SCENE: scene, DEPTH_PLANAR: depth}


if __name__ == "__main__":
    with open(sys.argv[2], encoding="ascii") as f:
        server = msgpackrpc.Server(FakeUnreal(json.load(f)), unpack_encoding="utf-8")
    server.listen(msgpackrpc.Address("127.0.0.1", int(sys.argv[1])))
    server.start()
