"""Ray casting of a posed mesh."""
import numpy as np
import open3d as o3d


def render(mesh, R, t, K, height, width):
    """-> depth (H, W), inf off the mesh, and normals (H, W, 3) in the object frame"""
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(np.asarray(mesh.vertices, np.float32), np.asarray(mesh.faces, np.uint32))
    u, v = np.meshgrid(np.arange(width) + 0.5, np.arange(height) + 0.5)
    directions = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones_like(u)], -1).reshape(-1, 3) @ R
    origins = np.broadcast_to(-R.T @ t, directions.shape)
    hits = scene.cast_rays(o3d.core.Tensor(np.concatenate([origins, directions], 1).astype(np.float32)))
    depth = hits["t_hit"].numpy().reshape(height, width)
    return depth, hits["primitive_normals"].numpy().reshape(height, width, 3)


def overlay(image, mesh, camera, K, color=(66, 133, 244), alpha=0.75):
    """The shaded mesh on top of the image. image: (H, W, 3) uint8"""
    depth, normals = render(mesh, camera.R, camera.t, K, *image.shape[:2])
    shade = 0.3 + 0.7 * np.abs(normals @ camera.R.T[:, 2])[..., None]
    out = image.astype(float)
    hit = np.isfinite(depth)
    out[hit] = (1 - alpha) * out[hit] + alpha * (shade * np.array(color))[hit]
    return out.astype(np.uint8)
