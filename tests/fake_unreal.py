"""Stand-in for an Unreal level running Cosys-AirSim, for tests without Unreal.

Speaks the plugin's network protocol and ray-traces a flat, speckled ground with
flames as spheres. It is written from the plugin's documentation (north-east-down
axes, image formats, segmentation by name) and shares no code with lustra, so a
mistake in lustra's conversions shows up as a mismatch.

    python tests/fake_unreal.py PORT SETTINGS_JSON
"""

import json
import re
import sys

import cosysairsim
import msgpackrpc
import numpy as np

GROUND_DOWN_M = 2.0  # the Player Start floats 2 m above the ground
SKY_DEPTH_M = 65504.0
SCENE, DEPTH_PLANAR, SEGMENTATION = 0, 1, 5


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
        self.colors = cosysairsim.VehicleClient.simGetSegmentationColorMap()
        self.objects = {}  # name -> [centre, radius, segmentation id]
        self.position, self.rotation = np.zeros(3), np.eye(3)
        self.speckle = np.random.default_rng(0).integers(40, 160, (512, 512), dtype=np.uint8)

    def ping(self):
        return True

    def getServerVersion(self):
        return 4

    def getMinRequiredClientVersion(self):
        return 4

    def simListSceneObjects(self, pattern):
        return [name for name in self.objects if re.fullmatch(pattern, name)]

    def simDestroyObject(self, name):
        return self.objects.pop(name, None) is not None

    def simSpawnObject(self, name, asset, pose, scale, physics, is_blueprint):
        if asset != "SM_LustraFire":
            return ""
        while name in self.objects:
            name += "_1"
        s = scale["x_val"]
        # The flame mesh stands on its origin: 0.84 m tall and 0.62 m wide at scale 1.
        centre = xyz(pose["position"]) - np.array([0.0, 0.0, 0.31 * s])
        self.objects[name] = [centre, 0.31 * s, len(self.objects)]
        return name

    def simSetSegmentationObjectID(self, pattern, object_id, is_regex):
        assert is_regex
        # Segmentation names are <mesh>_<component>_<object>_<number>.
        found = [
            o for name, o in self.objects.items()
            if re.fullmatch(pattern, f"SM_LustraFire_0_{name}_73517", re.IGNORECASE)
        ]
        for o in found:
            o[2] = object_id
        return bool(found)

    def simSetVehiclePose(self, pose, ignore_collision, vehicle):
        assert vehicle == self.vehicle
        self.position, self.rotation = xyz(pose["position"]), rotation(pose["orientation"])

    def simGetImages(self, requests, vehicle):
        assert vehicle == self.vehicle
        rendered = {}
        responses = []
        for request in requests:
            name, image_type = request["camera_name"], request["image_type"]
            if name not in rendered:
                rendered[name] = self.render(self.cameras[name])
            position, images = rendered[name]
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

    def render(self, camera):
        capture = camera["CaptureSettings"][0]
        width, height = capture["Width"], capture["Height"]
        focal = width / 2.0 / np.tan(np.deg2rad(capture["FOV_Degrees"]) / 2.0)
        # Camera axes: x forward, y right, z down.
        eye = self.position + self.rotation @ np.array([camera["X"], camera["Y"], camera["Z"]])
        v, u = np.mgrid[0:height, 0:width] + 0.5
        rays = np.stack([np.ones_like(u), (u - width / 2) / focal, (v - height / 2) / focal], axis=-1) @ self.rotation.T

        # With the forward component at 1, the ray parameter is the planar depth.
        with np.errstate(divide="ignore", invalid="ignore"):
            depth = (GROUND_DOWN_M - eye[2]) / rays[..., 2]
        depth[~((rays[..., 2] > 0) & (depth > 0))] = SKY_DEPTH_M
        ground = np.floor((eye + rays * depth[..., None])[..., :2] / 0.25).astype(np.int64) % 512
        grey = self.speckle[ground[..., 0], ground[..., 1]]
        scene = np.stack([grey, grey, grey // 2], axis=-1)
        scene[depth == SKY_DEPTH_M] = (120, 170, 250)
        segmentation = np.zeros((height, width, 3), dtype=np.uint8)

        for centre, radius, object_id in self.objects.values():
            offset = self.rotation.T @ (centre - eye)
            if offset[0] <= radius:
                continue
            col, row = width / 2 + focal * offset[1] / offset[0], height / 2 + focal * offset[2] / offset[0]
            reach = 2.0 * focal * radius / (offset[0] - radius) + 2
            window = (slice(max(0, int(row - reach)), max(0, int(row + reach))),
                      slice(max(0, int(col - reach)), max(0, int(col + reach))))
            part = rays[window]
            if part.size == 0:
                continue
            a = (part ** 2).sum(-1)
            b = part @ (centre - eye)
            root = b * b - a * ((centre - eye) @ (centre - eye) - radius ** 2)
            hit = np.where(root > 0, (b - np.sqrt(np.maximum(root, 0))) / a, np.inf)
            nearer = hit < depth[window]
            depth[window] = np.where(nearer, hit, depth[window])
            # Speckled orange, fixed to the flame, so stereo has something to match.
            surface = (eye + part * np.where(nearer, hit, 0)[..., None] - centre) / 0.2
            shade = self.speckle[tuple(np.moveaxis(np.floor(surface).astype(np.int64)[..., :2] % 512, -1, 0))]
            scene[window] = np.where(nearer[..., None],
                                     np.stack([np.full_like(shade, 250), shade, np.zeros_like(shade)], -1), scene[window])
            segmentation[window] = np.where(nearer[..., None], self.colors[object_id], segmentation[window])
        return eye, {SCENE: scene, DEPTH_PLANAR: depth, SEGMENTATION: segmentation}


if __name__ == "__main__":
    with open(sys.argv[2], encoding="ascii") as f:
        server = msgpackrpc.Server(FakeUnreal(json.load(f)), unpack_encoding="utf-8")
    server.listen(msgpackrpc.Address("127.0.0.1", int(sys.argv[1])))
    server.start()
