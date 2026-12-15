"""2D-3D correspondences between voxels and image patches, read from one cross-attention map.

A map is stored as its top-k entries per voxel: `idx` (N, k) patch indices and `prob` (N, k) attention weights.
"""
import numpy as np


def reverse_correspondences(idx, prob, n_patches):
    """2D->3D: the voxel that attends most to each patch, -1 if no voxel holds the patch. -> (n_patches,)"""
    voxel = np.repeat(np.arange(len(idx)), idx.shape[1])
    order = np.argsort(-prob.ravel(), kind="stable")[::-1]  # ascending, so the strongest voxel is written last
    matches = np.full(n_patches, -1)
    matches[idx.ravel()[order]] = voxel[order]
    return matches


def forward_correspondences(idx, prob, n_patches):
    """3D->2D: the patch of the highest dual-softmax weight for each voxel. -> (N,)"""
    column_sum = np.bincount(idx.ravel(), prob.ravel(), n_patches)
    dual = prob**2 / np.maximum(column_sum[idx], 1e-12)
    return idx[np.arange(len(idx)), dual.argmax(1)]


def mutual_correspondences(idx, prob, coords, patch_mask, radius=1):
    """The voxel-patch pairs on which both directions agree, up to `radius` voxels. -> (voxels, patches)"""
    idx, prob = idx.astype(np.int64), prob.astype(np.float64)
    forward = forward_correspondences(idx, prob, len(patch_mask))
    reverse = reverse_correspondences(idx, prob, len(patch_mask))
    reverse[~patch_mask] = -1
    back = reverse[forward]
    keep = (back >= 0) & (np.abs(coords[back] - coords).max(1) <= radius)
    return np.nonzero(keep)[0], forward[keep]


def pool_correspondences(maps, coords, patch_mask):
    """The mutual correspondences of all maps, each voxel-patch pair once. -> (voxels, patches)"""
    pairs = [np.stack(mutual_correspondences(idx, prob, coords, patch_mask), 1) for idx, prob in maps]
    return np.unique(np.concatenate(pairs), axis=0).T
