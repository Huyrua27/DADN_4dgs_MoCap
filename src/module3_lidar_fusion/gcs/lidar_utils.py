"""LiDAR point cloud utilities: voxel downsample, nearest neighbor."""
import numpy as np
from scipy.spatial import cKDTree


def voxel_downsample(points: np.ndarray, voxel_size: float = 0.02) -> np.ndarray:
    """Voxel grid downsampling using centroid per occupied voxel."""
    if points.size == 0:
        return points.astype(np.float32).reshape(-1, 3)

    pts = np.asarray(points, dtype=np.float32)
    keys = np.floor(pts / float(voxel_size)).astype(np.int64)
    unique_keys, inverse = np.unique(keys, axis=0, return_inverse=True)

    out = np.zeros((unique_keys.shape[0], 3), dtype=np.float64)
    counts = np.bincount(inverse)
    np.add.at(out, inverse, pts)
    out /= counts[:, None]
    return out.astype(np.float32)


def compute_nearest_distances(query_pts: np.ndarray, ref_pts: np.ndarray) -> np.ndarray:
    """Return distance from each query point to its nearest ref point."""
    q = np.asarray(query_pts, dtype=np.float32).reshape(-1, 3)
    r = np.asarray(ref_pts, dtype=np.float32).reshape(-1, 3)
    if q.shape[0] == 0:
        return np.zeros((0,), dtype=np.float32)
    if r.shape[0] == 0:
        return np.full((q.shape[0],), np.inf, dtype=np.float32)
    tree = cKDTree(r)
    dists, _ = tree.query(q, k=1)
    return dists.astype(np.float32)
