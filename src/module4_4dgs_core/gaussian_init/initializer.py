"""
Gaussian Initialization — seed from LiDAR point cloud + random fill.
Inputs: point cloud from Module 1.
"""
import torch
import numpy as np


class GaussianInitializer:
    """
    Initialize 3D Gaussian parameters from a LiDAR seed point cloud.

    Args:
        num_random_fill : extra random Gaussians to fill textureless regions
        init_scale      : initial scale for all Gaussians (meters)
        init_opacity    : initial opacity value
    """

    def __init__(
        self,
        num_random_fill: int = 5000,
        init_scale: float = 0.01,
        init_opacity: float = 0.8,
    ):
        self.num_random_fill = num_random_fill
        self.init_scale = init_scale
        self.init_opacity = init_opacity

    def from_point_cloud(self, lidar_points: np.ndarray) -> dict:
        """
        Build initial Gaussian set from LiDAR point cloud.

        Args:
            lidar_points : (N, 3) float32 world-space LiDAR points
        Returns:
            gaussians dict:
                means      : (N+K, 3) positions
                scales     : (N+K, 3) log-scale
                rotations  : (N+K, 4) quaternion
                opacities  : (N+K, 1) logit-opacity
                colors     : (N+K, 3) rgb seed
        """
        pts = np.asarray(lidar_points, dtype=np.float32).reshape(-1, 3)
        if pts.shape[0] == 0:
            pts = np.zeros((1, 3), dtype=np.float32)

        pmin, pmax = pts.min(axis=0), pts.max(axis=0)
        fill = self.random_fill((pmin, pmax), self.num_random_fill)
        means = np.concatenate([pts, fill], axis=0).astype(np.float32)
        n = means.shape[0]

        scales = np.full((n, 3), np.log(max(self.init_scale, 1e-6)), dtype=np.float32)
        rotations = np.zeros((n, 4), dtype=np.float32)
        rotations[:, 0] = 1.0

        op = np.clip(self.init_opacity, 1e-4, 1 - 1e-4)
        opacities = np.full((n, 1), np.log(op / (1.0 - op)), dtype=np.float32)
        colors = np.full((n, 3), 0.5, dtype=np.float32)

        return {
            "means": torch.from_numpy(means),
            "scales": torch.from_numpy(scales),
            "rotations": torch.from_numpy(rotations),
            "opacities": torch.from_numpy(opacities),
            "colors": torch.from_numpy(colors),
        }

    def random_fill(self, bounds: tuple, n: int) -> np.ndarray:
        """
        Sample random points within a bounding box to fill empty regions.

        Args:
            bounds : ((xmin,ymin,zmin), (xmax,ymax,zmax))
            n      : number of random Gaussians
        Returns:
            (n, 3) float32
        """
        if n <= 0:
            return np.zeros((0, 3), dtype=np.float32)
        bmin = np.asarray(bounds[0], dtype=np.float32)
        bmax = np.asarray(bounds[1], dtype=np.float32)
        if np.allclose(bmin, bmax):
            bmax = bmin + 1e-2
        u = np.random.rand(n, 3).astype(np.float32)
        return bmin[None, :] + (bmax - bmin)[None, :] * u
