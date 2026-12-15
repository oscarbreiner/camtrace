"""RANSAC-PnP and Levenberg-Marquardt fits of one camera to 2D-3D correspondences.

X: (n, 3) voxel centres. U: (n, 2) patch centres in crop units. K: intrinsics in crop units.
A camera maps x to R x + t (OpenCV axes: x right, y down, z forward).
"""
import cv2
import numpy as np
from scipy.ndimage import binary_dilation, distance_transform_edt, map_coordinates
from scipy.optimize import least_squares
from scipy.spatial import cKDTree

MIN_CORRESPONDENCES = 6


def rotation(rvec):
    return cv2.Rodrigues(np.asarray(rvec, np.float64))[0]


def project(X, R, t, K):
    """-> (n, 2) image points, (n,) depths"""
    Y = X @ R.T + t
    return (Y @ K.T)[:, :2] / np.maximum(Y[:, 2:], 1e-9), Y[:, 2]


def hypotheses(X, U, K, iters, seed):
    """AP3P cameras from random samples of 4 correspondences. -> yields (sample, rvec, t)"""
    rng = np.random.default_rng(seed)
    for _ in range(iters):
        j = rng.choice(len(X), 4, replace=False)
        try:
            ok, rvec, t = cv2.solvePnP(X[j], U[j], K, None, flags=cv2.SOLVEPNP_AP3P)
        except cv2.error:
            continue
        if ok and (project(X[j], rotation(rvec), t.ravel(), K)[1] > 0).all():
            yield j, rvec.ravel(), t.ravel()


def fit_depth(X, U, P, K, pixel_thr=1.5, depth_thr=0.1, iters=2000, seed=0):
    """CamTrace: position and depth. P: (n, 3) scene points at the patch centres. -> (R, t, scale) or None"""
    if len(X) < MIN_CORRESPONDENCES:
        return None
    low, high = np.percentile(P, [5, 95], 0)
    depth_thr = depth_thr * np.linalg.norm(high - low)

    def inliers(rvec, t, s):
        u, z = project(X, rotation(rvec), t, K)
        return (z > 0) & (np.linalg.norm(u - U, axis=1) < pixel_thr) & (np.abs(s * z - P[:, 2]) < depth_thr)

    best = np.zeros(len(X), bool)
    for j, rvec, t in hypotheses(X, U, K, iters, seed):
        s = np.median(P[j, 2] / project(X[j], rotation(rvec), t, K)[1])
        support = inliers(rvec, t, s)
        if support.sum() > best.sum():
            best, x = support, np.r_[rvec, t, np.log(s)]

    for _ in range(2):
        if best.sum() < MIN_CORRESPONDENCES:
            return None
        Xi, Ui, zi = X[best], U[best], P[best, 2]

        def residuals(x):
            u, z = project(Xi, rotation(x[:3]), x[3:6], K)
            return np.r_[((u - Ui) / pixel_thr).ravel(), (np.exp(x[6]) * z - zi) / depth_thr]

        x = least_squares(residuals, x, method="lm").x
        best = inliers(x[:3], x[3:6], np.exp(x[6]))
    return (rotation(x[:3]), x[3:6], np.exp(x[6])) if best.sum() >= MIN_CORRESPONDENCES else None


def fit_silhouette(X, U, K, V, mask, K_image, pixel_thr=1.5, iters=2000, seed=0):
    """CamTrace-S: no depth, the object mask instead. V: (m, 3) mesh vertices. -> (R, t) or None"""
    if len(X) < MIN_CORRESPONDENCES:
        return None
    coarse = SilhouetteIoU(V, mask, K_image)

    def inliers(rvec, t):
        u, z = project(X, rotation(rvec), t, K)
        return (z > 0) & (np.linalg.norm(u - U, axis=1) < pixel_thr)

    x, best = None, -1.0
    for _, rvec, t in hypotheses(X, U, K, iters, seed):
        n = inliers(rvec, t).sum()
        if n < MIN_CORRESPONDENCES:
            continue
        score = n * coarse(rotation(rvec), t)
        if score > best:
            x, best = np.r_[rvec, t], score
    if x is None:
        return None

    silhouette = SilhouetteError(V, mask, K_image, unit=pixel_thr * K_image[0, 0] / K[0, 0])
    for _ in range(2):
        support = inliers(x[:3], x[3:6])
        if support.sum() < MIN_CORRESPONDENCES:
            break
        Xi, Ui = X[support], U[support]

        def residuals(x):
            R = rotation(x[:3])
            matches = (project(Xi, R, x[3:6], K)[0] - Ui) / pixel_thr
            outside, uncovered = silhouette(R, x[3:6])
            return np.r_[matches.ravel(), outside * np.sqrt(len(Xi) / len(outside)),
                         uncovered * np.sqrt(len(Xi) / len(uncovered))]

        x = least_squares(residuals, x, loss="soft_l1", max_nfev=200).x
    return rotation(x[:3]), x[3:6]


def subset(points, n, seed):
    return points[np.random.default_rng(seed).choice(len(points), min(n, len(points)), replace=False)]


class SilhouetteIoU:
    """A fast IoU of the projected mesh and the mask, on a coarse grid around the object."""

    def __init__(self, V, mask, K, size=64):
        self.V, self.K, self.size = subset(V, 1000, 1), K, size
        xy = np.argwhere(mask)[:, ::-1]
        half = np.ptp(xy, axis=0).max() + 1.0
        self.origin, self.cell = xy.mean(0) - half, 2 * half / size
        self.mask = self.rasterize(xy)

    def rasterize(self, xy):
        g = np.floor((xy - self.origin) / self.cell).astype(int)
        g = g[((g >= 0) & (g < self.size)).all(1)]
        grid = np.zeros((self.size, self.size), bool)
        grid[g[:, 1], g[:, 0]] = True
        return grid

    def __call__(self, R, t):
        grid = binary_dilation(self.rasterize(project(self.V, R, t, self.K)[0]))
        return (grid & self.mask).sum() / (grid | self.mask).sum()


class SilhouetteError:
    """Distances between the projected mesh and the mask, both ways, in multiples of `unit` pixels."""

    def __init__(self, V, mask, K, unit):
        rng = np.random.default_rng(0)
        self.V = V[rng.choice(len(V), min(2000, len(V)), replace=False)]
        contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        contour = np.concatenate([c[:, 0] for c in contours]).astype(float)
        self.contour = contour[rng.choice(len(contour), min(400, len(contour)), replace=False)]
        self.K, self.unit, self.distance = K, unit, distance_transform_edt(~mask)

    def __call__(self, R, t):
        u = project(self.V, R, t, self.K)[0]
        limit = np.array(self.distance.shape[::-1]) - 1
        inside = np.clip(u, 0, limit)
        outside = map_coordinates(self.distance, inside[:, ::-1].T, order=1) + np.abs(u - inside).sum(1)
        uncovered = cKDTree(u).query(self.contour)[0]
        return outside / self.unit, uncovered / self.unit
