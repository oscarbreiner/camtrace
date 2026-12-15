"""Scene depth and intrinsics from MoGe-2."""
from functools import lru_cache

import numpy as np
import torch

MODEL = "Ruicheng/moge-2-vitl"


@lru_cache
def load_model():
    from moge.model.v2 import MoGeModel
    return MoGeModel.from_pretrained(MODEL).cuda().eval()


def estimate_scene(image, K=None):
    """image: (H, W, 3) uint8. Pass K if the intrinsics are known. -> K (3, 3), scene points (H, W, 3)"""
    height, width = image.shape[:2]
    fov_x = None if K is None else float(np.degrees(2 * np.arctan(width / 2 / K[0, 0])))
    with torch.no_grad():
        out = load_model().infer(torch.from_numpy(image / 255).float().permute(2, 0, 1).cuda(), fov_x=fov_x)
    out = {k: v.cpu().numpy() for k, v in out.items()}
    if K is None:
        K = np.diag([width, height, 1.0]) @ out["intrinsics"]
    z = np.where(out["mask"], out["depth"], np.nan)
    u, v = np.meshgrid(np.arange(width) + 0.5, np.arange(height) + 0.5)
    return K, np.stack([(u - K[0, 2]) / K[0, 0] * z, (v - K[1, 2]) / K[1, 1] * z, z], -1)
