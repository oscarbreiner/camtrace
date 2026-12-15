"""CamTrace: the camera of a generated object, from the cross-attention of its generator."""
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import binary_dilation

from .camera_fit import fit_depth, fit_silhouette
from .correspondences import pool_correspondences

CROP_UNITS = 37  # the crop is 37 units wide; 1 unit is one DINOv2 patch of a 518 px crop
VOXEL_GRID = 32


@dataclass
class View:
    """The input image of the object. All fields share one pixel grid (H, W)."""
    K: np.ndarray            # (3, 3) intrinsics
    mask: np.ndarray         # (H, W) bool, the object
    crop_box: tuple          # (x0, y0, x1, y1), the crop that the generator sees
    points: np.ndarray = None  # (H, W, 3) scene points in the camera frame, e.g. from MoGe-2


@dataclass
class Attention:
    """The attention of the selected heads."""
    coords: np.ndarray       # (N, 3) integer voxel coordinates on the 32^3 grid
    maps: dict               # {(step, head): (idx (N, k), prob (N, k))}, the top-k patches of each voxel
    patch_grid: int = 37     # patches per side of the crop


@dataclass
class Camera:
    """x_cam = scale * (R x + t), for x in the object frame of the generator (cube [-0.5, 0.5]^3).

    The scale matches the scene depth. It is 1 without depth. It does not change the projection.
    """
    R: np.ndarray
    t: np.ndarray
    scale: float = 1.0

    def place(self, X):
        return self.scale * (X @ self.R.T + self.t)


def voxel_centres(coords):
    return (coords.astype(np.float64) + 0.5) / VOXEL_GRID - 0.5


def patch_centres(grid):
    """-> (grid^2, 2) in crop units"""
    i = np.arange(grid * grid)
    return (np.stack([i % grid, i // grid], 1) + 0.5) * CROP_UNITS / grid


def crop_transform(box):
    """The 3x3 matrix from image pixels to crop units."""
    x0, y0, x1, y1 = box
    sx, sy = CROP_UNITS / (x1 - x0), CROP_UNITS / (y1 - y0)
    return np.array([[sx, 0, -x0 * sx], [0, sy, -y0 * sy], [0, 0, 1.0]])


def lookup(image, U, box):
    """The image value at crop positions U. -> values, inside (bool)"""
    x0, y0, x1, y1 = box
    x, y = np.floor(U * np.array([x1 - x0, y1 - y0]) / CROP_UNITS + np.array([x0, y0])).astype(int).T
    H, W = image.shape[:2]
    inside = (x >= 0) & (x < W) & (y >= 0) & (y < H)
    return image[np.clip(y, 0, H - 1), np.clip(x, 0, W - 1)], inside


def object_patches(view, grid):
    """The patches on the object mask, dilated by one patch. -> (grid^2,) bool"""
    value, inside = lookup(view.mask, patch_centres(grid), view.crop_box)
    return binary_dilation((value & inside).reshape(grid, grid)).ravel()


def estimate_camera(attention, view, vertices=None):
    """Recover the camera of a generated object.

    With `view.points`, CamTrace uses the scene depth. Without it, CamTrace-S uses the mask and needs the mesh
    `vertices` (m, 3) in the object frame. Returns a Camera, or None if the fit fails.
    """
    grid = attention.patch_grid
    voxels, patches = pool_correspondences(attention.maps.values(), attention.coords.astype(int), object_patches(view, grid))
    X, U = voxel_centres(attention.coords)[voxels], patch_centres(grid)[patches]
    K = crop_transform(view.crop_box) @ view.K

    if view.points is not None:
        P, inside = lookup(view.points, U, view.crop_box)
        keep = inside & lookup(view.mask, U, view.crop_box)[0] & np.isfinite(P).all(1) & (P[:, 2] > 0)
        pose = fit_depth(X[keep], U[keep], P[keep].astype(np.float64), K)
    else:
        if vertices is None:
            raise ValueError("CamTrace-S needs the mesh vertices")
        pose = fit_silhouette(X, U, K, np.asarray(vertices, np.float64), view.mask, view.K)
    return None if pose is None else Camera(*pose)
