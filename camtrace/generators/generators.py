"""The image-to-3D generators. Each one returns its mesh, the attention of its selected heads and its image crop."""
import os
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import trimesh
from PIL import Image

from ..method.attention_heads import ATTENTION_HEADS
from ..method.readout import Attention
from .attention_capture import AttentionCapture

THIRD_PARTY = Path(__file__).parents[2] / "third_party"
os.environ.setdefault("SPCONV_ALGO", "native")


@dataclass
class Generation:
    mesh: trimesh.Trimesh    # in the object frame of the generator
    attention: Attention
    crop_box: tuple          # (x0, y0, x1, y1) in image pixels


def crop_object(image, mask, size, margin=1.2):
    """A square crop around the object, on black, as in the preprocessing of TRELLIS.

    image: (H, W, 3) uint8, mask: (H, W) bool. -> RGBA image, box
    """
    rows, columns = np.nonzero(mask)
    x0, x1, y0, y1 = columns.min(), columns.max(), rows.min(), rows.max()
    cx, cy, half = (x0 + x1) / 2, (y0 + y1) / 2, max(x1 - x0, y1 - y0) / 2 * margin
    box = (int(cx - half), int(cy - half), int(cx + half), int(cy + half))
    rgba = Image.fromarray(np.dstack([image, mask.astype(np.uint8) * 255]))
    crop = np.array(rgba.crop(box).resize((size, size), Image.Resampling.LANCZOS))
    crop[..., :3] = (crop[..., :3] * (crop[..., 3:] / 255)).astype(np.uint8)
    return Image.fromarray(crop), box


def to_trimesh(vertices, faces, colors=None):
    if colors is not None:
        colors = (colors.detach().float().clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)
    return trimesh.Trimesh(vertices.detach().cpu().numpy(), faces.cpu().numpy(), vertex_colors=colors, process=False)


class Trellis:
    """TRELLIS, and the base of the generators built on it."""
    name, repository, margin, size = "trellis", "TRELLIS", 1.2, 518

    def __init__(self):
        sys.path.insert(0, str(THIRD_PARTY / self.repository))
        self.pipeline = self.load()
        self.pipeline.cuda()

    def load(self):
        from trellis.pipelines import TrellisImageTo3DPipeline
        return TrellisImageTo3DPipeline.from_pretrained("microsoft/TRELLIS-image-large")

    def blocks(self):
        return self.pipeline.models["slat_flow_model"].blocks

    def run(self, crop, seed):
        mesh = self.pipeline.run(crop.convert("RGB"), seed=seed, formats=["mesh"], preprocess_image=False)["mesh"][0]
        return to_trimesh(mesh.vertices, mesh.faces, mesh.vertex_attrs[:, :3])

    def generate(self, image, mask, points=None, seed=42, attention_heads=None):
        """image: (H, W, 3) uint8, mask: (H, W) bool, points: (H, W, 3) scene points (only SAM 3D reads them)."""
        crop, box = crop_object(image, mask, self.size, self.margin)
        with AttentionCapture(self.blocks(), attention_heads or ATTENTION_HEADS[self.name]) as capture:
            mesh = self.run(crop, seed)
        return Generation(mesh, capture.attention(), box)


class Amodal3R(Trellis):
    name, repository = "amodal3r", "Amodal3R"

    def load(self):
        from amodal3r.pipelines import Amodal3RImageTo3DPipeline
        return Amodal3RImageTo3DPipeline.from_pretrained("Sm0kyWu/Amodal3R")

    def run(self, crop, seed):
        visible, background = 188, 255  # the mask values of Amodal3R
        mask = Image.fromarray(np.where(np.array(crop)[..., 3] > 127, visible, background).astype(np.uint8))
        mesh = self.pipeline.run_multi_image([crop.convert("RGB")], [mask], seed=seed, formats=["mesh"])["mesh"][0]
        return to_trimesh(mesh.vertices, mesh.faces, mesh.vertex_attrs[:, :3])


class Hi3DGen(Trellis):
    """Generates from a normal map, which StableNormal predicts from the crop."""
    name, repository, size = "hi3dgen", "Hi3DGen", 1024

    def load(self):
        from hi3dgen.pipelines import Hi3DGenPipeline
        self.normal_predictor = torch.hub.load("hugoycj/StableNormal", "StableNormal_turbo", trust_repo=True,
                                               yoso_version="yoso-normal-v1-8-1")
        return Hi3DGenPipeline.from_pretrained("Stable-X/trellis-normal-v0-1")

    def run(self, crop, seed):
        normals = self.normal_predictor(crop, resolution=768, match_input_resolution=True, data_type="object")
        mesh = self.pipeline.run(normals, seed=seed, formats=["mesh"], preprocess_image=False,
                                 sparse_structure_sampler_params={"steps": 50, "cfg_strength": 3},
                                 slat_sampler_params={"steps": 6, "cfg_strength": 3})["mesh"][0]
        return to_trimesh(mesh.vertices, mesh.faces)


class Trellis2(Trellis):
    name, repository, margin, size = "trellis2", "TRELLIS.2", 1.0, 512

    def load(self):
        from trellis2.pipelines import Trellis2ImageTo3DPipeline
        return Trellis2ImageTo3DPipeline.from_pretrained("microsoft/TRELLIS.2-4B")

    def blocks(self):
        return self.pipeline.models["shape_slat_flow_model_512"].blocks

    def run(self, crop, seed):
        mesh = self.pipeline.run(crop.convert("RGB"), seed=seed, preprocess_image=False, pipeline_type="512")[0]
        return to_trimesh(mesh.vertices, mesh.faces, mesh.query_vertex_attrs()[:, :3])


class Sam3D(Trellis):
    """Takes the full photo and the scene points."""
    name, repository = "sam3d", "sam-3d-objects"

    def __init__(self):
        sys.path.insert(0, str(THIRD_PARTY / self.repository))
        os.environ.setdefault("LIDRA_SKIP_INIT", "true")
        from hydra.utils import instantiate
        from omegaconf import OmegaConf
        checkpoints = THIRD_PARTY / self.repository / "checkpoints" / "hf"
        config = OmegaConf.load(checkpoints / "pipeline.yaml")
        config.rendering_engine, config.compile_model, config.workspace_dir = "pytorch3d", False, str(checkpoints)
        self.pipeline = instantiate(config)
        self.pipeline.postprocess_slat_output = lambda outputs, *_: outputs  # keep the mesh of the decoder

    def blocks(self):
        return self.pipeline.models["slat_generator"].reverse_fn.backbone.blocks

    def generate(self, image, mask, points=None, seed=42, attention_heads=None):
        _, box = crop_object(image, mask, self.size, self.margin)
        rgba = np.dstack([image, mask.astype(np.uint8) * 255])
        if points is not None:
            points = torch.from_numpy((points * [-1, -1, 1]).astype(np.float32))  # OpenCV to PyTorch3D axes
        with AttentionCapture(self.blocks(), attention_heads or ATTENTION_HEADS[self.name]) as capture:
            mesh = self.pipeline.run(rgba, seed=seed, pointmap=points, decode_formats=["mesh"])["mesh"][0]
        return Generation(to_trimesh(mesh.vertices, mesh.faces, mesh.vertex_attrs[:, :3]), capture.attention(), box)


GENERATORS = {generator.name: generator for generator in (Trellis, Amodal3R, Hi3DGen, Trellis2, Sam3D)}
