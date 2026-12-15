"""The layout metrics of SAM 3D: ICP-Rot, ADD-S, ADD-S@0.1 and 3D IoU."""
import numpy as np
import open3d as o3d
import trimesh
from scipy.spatial import ConvexHull, cKDTree
from scipy.spatial.distance import pdist

from camtrace.utils.render import render

N_POINTS = 20000


def sample_surface(mesh):
    return np.asarray(trimesh.sample.sample_surface(mesh, N_POINTS, seed=0)[0])


def depth_scale(depth, reference, mask):
    """The scale about the camera centre that aligns the rendered depth with the reference depth."""
    hit = np.isfinite(depth)
    valid = np.isfinite(reference) & (reference > 0) & mask
    both = hit & valid
    if both.sum() >= 20:
        return np.median(reference[both] / depth[both])
    return np.median(reference[valid]) / np.median(depth[hit])


def icp_rotation(source, target, diameter):
    """The rotation (degrees) that ICP needs to align two posed point clouds."""
    clouds = [o3d.geometry.PointCloud(o3d.utility.Vector3dVector(p)) for p in (source, target)]
    init = np.eye(4)
    init[:3, 3] = target.mean(0) - source.mean(0)
    registration = o3d.pipelines.registration
    result = registration.registration_icp(*clouds, diameter, init,
                                           registration.TransformationEstimationPointToPoint(),
                                           registration.ICPConvergenceCriteria(max_iteration=50))
    if len(result.correspondence_set) < 3:
        return np.nan
    return np.degrees(np.arccos(np.clip((np.trace(result.transformation[:3, :3]) - 1) / 2, -1, 1)))


def box_iou(a, b):
    low, high = np.maximum(a.min(0), b.min(0)), np.minimum(a.max(0), b.max(0))
    inter = np.prod(np.clip(high - low, 0, None))
    return inter / (np.prod(np.ptp(a, 0)) + np.prod(np.ptp(b, 0)) - inter)


def layout_metrics(mesh, R, t, true_mesh, K, mask, reference_depth):
    """Score a generated mesh under a camera against the true mesh in the camera frame. -> dict, or None"""
    depth = render(mesh, R, t, K, *mask.shape)[0]
    if not np.isfinite(depth).any():
        return None
    pred = depth_scale(depth, reference_depth, mask) * (sample_surface(mesh) @ R.T + t)
    true = sample_surface(true_mesh)
    diameter = pdist(true[ConvexHull(true).vertices]).max()
    distance = cKDTree(true).query(pred)[0].mean() + cKDTree(pred).query(true)[0].mean()
    add_s = distance / (2 * diameter)
    return {"ADD-S@0.1": float(add_s < 0.1), "ICP-Rot": float(icp_rotation(pred, true, diameter)),
            "ADD-S": float(add_s), "3D IoU": float(box_iou(pred, true))}
