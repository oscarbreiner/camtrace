"""Select the attention heads that reveal the camera. Run once per generator. It needs no pose labels.

  python select_attention_heads.py --generator trellis --images <folder>

<folder> holds about 20 photos with one object mask each: <name>.jpg and <name>_mask.png.
"""
import argparse
from multiprocessing import get_context
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from camtrace import ATTENTION_HEADS, View
from camtrace.generators import GENERATORS
from camtrace.method.attention_heads import AttentionHeads
from camtrace.method.correspondences import reverse_correspondences
from camtrace.method.readout import crop_transform, object_patches, patch_centres, voxel_centres
from camtrace.utils.scene_depth import estimate_scene


def inlier_fraction(idx, prob, coords, view, patch_grid=37):
    """The share of the 2D->3D correspondences of one attention map that agree with a single camera."""
    matches = reverse_correspondences(idx.astype(np.int64), prob.astype(np.float64), patch_grid**2)
    matches[~object_patches(view, patch_grid)] = -1
    patches = np.nonzero(matches >= 0)[0]
    if len(patches) < 6:
        return 0.0
    X, U = voxel_centres(coords)[matches[patches]], patch_centres(patch_grid)[patches]
    K = crop_transform(view.crop_box) @ view.K
    cv2.setRNGSeed(0)
    try:
        ok, rvec, t, inliers = cv2.solvePnPRansac(X, U, K, None, iterationsCount=300, reprojectionError=1.5,
                                                  confidence=0.999, flags=cv2.SOLVEPNP_EPNP)
    except cv2.error:
        return 0.0
    if not ok or inliers is None:
        return 0.0
    depth = (voxel_centres(coords) @ cv2.Rodrigues(rvec)[0].T + t.ravel())[:, 2]
    return len(inliers) / len(X) if (depth > 0).all() else 0.0


def select_heads(fractions, n_heads=8):
    """The heads with the highest mean inlier fraction. fractions: (images, flow steps, heads)"""
    return np.argsort(-np.mean(fractions, axis=(0, 1)), kind="stable")[:n_heads]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--generator", choices=GENERATORS, required=True)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()

    generator = GENERATORS[args.generator]()
    config = ATTENTION_HEADS[args.generator]
    blocks = generator.blocks()
    heads = range(len(blocks) * blocks[0].cross_attn.num_heads)
    every_head = AttentionHeads(tuple(heads), config.steps, config.patch_grid)

    fractions = []
    with get_context("spawn").Pool(args.workers) as pool:
        for path in sorted(args.images.glob("*.jpg")):
            image = np.array(Image.open(path).convert("RGB"))
            mask = np.array(Image.open(path.with_name(path.stem + "_mask.png")).convert("L")) > 127
            K, points = estimate_scene(image)
            generation = generator.generate(image, mask, points, attention_heads=every_head)
            view, attention = View(K, mask, generation.crop_box), generation.attention
            jobs = [(*attention.maps[step, head], attention.coords, view, config.patch_grid)
                    for step in config.steps for head in heads]
            fractions.append(np.reshape(pool.starmap(inlier_fraction, jobs, chunksize=16), (len(config.steps), len(heads))))
            print(path.name, flush=True)
    print("attention heads:", *select_heads(fractions))


if __name__ == "__main__":
    main()
