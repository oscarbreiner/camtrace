"""The two benchmarks: SA-3DAO and Aria Digital Twin (ADT)."""
import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image

SPLITS = Path(__file__).parent / "splits"


@dataclass
class Sample:
    image: np.ndarray          # (H, W, 3) uint8
    mask: np.ndarray           # (H, W) bool
    K: np.ndarray              # (3, 3)


@dataclass
class Truth:
    mesh: trimesh.Trimesh      # the true mesh in the camera frame (x right, y down, z forward)
    depth: np.ndarray          # (H, W) the reference depth, which fixes the scale of every method
    mask: np.ndarray           # (H, W) bool
    K: np.ndarray              # (3, 3)


def load_mesh(path):
    return trimesh.load(path, force="mesh", process=False)


def moved(mesh, R, t):
    return trimesh.Trimesh(mesh.vertices @ R.T + t, mesh.faces, process=False)


class SA3DAO:
    """root: the folder with one subfolder per object."""

    def __init__(self, root):
        self.root = Path(root)
        self.names = (SPLITS / "sa3dao.txt").read_text().split()

    def pose(self, name):
        return json.loads((self.root / name / "pose.json").read_text())

    def sample(self, name):
        image = np.array(Image.open(self.root / name / "image.jpg").convert("RGB"))
        mask = np.array(Image.open(self.root / name / "mask.jpg").convert("L")) > 127
        pose = self.pose(name)
        ratio = pose["image_resize_ratio"]  # pose.json holds the K of the downsized image
        return Sample(image, mask, np.diag([ratio, ratio, 1]) @ pose["intrinsic_matrix"])

    def truth(self, name):
        pose, folder = self.pose(name), self.root / name
        width, height = pose["image_size"]
        mask = Image.open(folder / "mask.jpg").convert("L").resize((width, height), Image.Resampling.BILINEAR)
        depth = np.asarray(trimesh.load(folder / "pointmap.ply").vertices)[:, 2].reshape(height, width)
        mesh = moved(load_mesh(folder / "mesh.glb"), np.array(pose["RR"]), np.array(pose["TT"]))
        return Truth(mesh, depth, np.array(mask) > 127, np.array(pose["intrinsic_matrix"]))


class ADT:
    """root: the ADT sequences, one folder each, and the object models in objects/. Needs projectaria-tools."""
    SIZE, FOCAL, RGB = 1024, 560.0, "214-1"

    def __init__(self, root, split="test"):
        self.root = Path(root)
        frames = json.loads((SPLITS / "adt.json").read_text())[split]
        self.objects = {f"{f['sequence']}_{f['timestamp_ns']}_{uid}": (f["sequence"], f["timestamp_ns"], uid)
                        for f in frames for uid in f["objects"]}
        self.names = list(self.objects)

    @lru_cache(1)
    def provider(self, sequence):
        from projectaria_tools.projects import adt
        paths = adt.AriaDigitalTwinDataPathsProvider(str(self.root / sequence)).get_datapaths()
        return adt.AriaDigitalTwinDataProvider(paths)

    @lru_cache(1)
    def frame(self, sequence, time):
        """The fisheye frame as an upright pinhole image. -> image, object ids, depth, K, T_world_camera"""
        from projectaria_tools.core import calibration
        from projectaria_tools.core.stream_id import StreamId
        from projectaria_tools.projects import adt
        provider, stream = self.provider(sequence), StreamId(self.RGB)
        fisheye = provider.get_aria_camera_calibration(stream)
        pinhole = calibration.get_linear_camera_calibration(self.SIZE, self.SIZE, self.FOCAL, "camera-rgb",
                                                            fisheye.get_transform_device_camera())
        upright = calibration.rotate_camera_calib_cw90deg(pinhole)

        def read(get, undistort):
            image = get(time, stream).data().to_numpy_array()
            return np.rot90(undistort(image, pinhole, fisheye), k=3).copy()

        image = read(provider.get_aria_image_by_timestamp_ns, calibration.distort_by_calibration)
        ids = read(provider.get_segmentation_image_by_timestamp_ns, calibration.distort_label_by_calibration)
        depth = read(provider.get_depth_image_by_timestamp_ns, calibration.distort_label_by_calibration) / 1000
        (fx, fy), (cx, cy) = upright.get_focal_lengths(), upright.get_principal_point()
        K = np.array([[fx, 0, cx + 0.5], [0, fy, cy + 0.5], [0, 0, 1]])
        device = adt.get_interpolated_aria_3d_pose_at_timestamp_ns(provider, time).data().transform_scene_device
        T_world_camera = device.to_matrix() @ upright.get_transform_device_camera().to_matrix()
        return image, ids, depth, K, T_world_camera

    def sample(self, name):
        sequence, time, uid = self.objects[name]
        image, ids, _, K, _ = self.frame(sequence, time)
        return Sample(image, ids == uid, K)

    def truth(self, name):
        sequence, time, uid = self.objects[name]
        _, ids, depth, K, T_world_camera = self.frame(sequence, time)
        provider = self.provider(sequence)
        box = provider.get_object_3d_boundingboxes_by_timestamp_ns(time).data()[uid]
        T = np.linalg.inv(T_world_camera) @ box.transform_scene_object.to_matrix()
        model = provider.get_instance_info_by_id(uid).name
        mesh = load_mesh(self.root / "objects" / f"ADT_1_1_{model}_3d-asset.glb")
        return Truth(moved(mesh, T[:3, :3], T[:3, 3]), depth, ids == uid, K)


DATASETS = {"sa3dao": SA3DAO, "adt": ADT}
