"""From one photo to a placed object."""
import json
from dataclasses import dataclass

import numpy as np
import trimesh

from .method.readout import Camera, View, estimate_camera
from .utils.scene_depth import estimate_scene


@dataclass
class PlacedObject:
    mesh: trimesh.Trimesh  # in the object frame
    camera: Camera         # None if CamTrace found no camera
    K: np.ndarray

    def save(self, folder):
        """Writes mesh.glb and camera.json, and placed.glb: the mesh in the camera frame (x right, y down, z forward)."""
        folder.mkdir(parents=True, exist_ok=True)
        self.mesh.export(folder / "mesh.glb")
        if self.camera is None:
            return
        camera = {"R": self.camera.R.tolist(), "t": self.camera.t.tolist(), "scale": float(self.camera.scale), "K": self.K.tolist()}
        (folder / "camera.json").write_text(json.dumps(camera, indent=1))
        placed = self.mesh.copy()
        placed.vertices = self.camera.place(placed.vertices)
        placed.export(folder / "placed.glb")


def place_object(generator, image, mask, K=None, use_depth=True, seed=42):
    """image: (H, W, 3) uint8, mask: (H, W) bool, K: intrinsics in pixels, estimated by MoGe-2 if None.
    use_depth: CamTrace if True, else CamTrace-S."""
    K, points = estimate_scene(image, K)
    generation = generator.generate(image, mask, points, seed)
    view = View(K, mask, generation.crop_box, points if use_depth else None)
    return PlacedObject(generation.mesh, estimate_camera(generation.attention, view, generation.mesh.vertices), K)
