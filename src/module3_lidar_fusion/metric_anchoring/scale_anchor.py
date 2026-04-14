"""
Metric Scale Anchoring — align Gaussian scene to LiDAR metric scale.
Ensures the 4DGS scene is 1:1 metric-accurate (target: 1-3 cm error).
"""
import numpy as np
import torch


class MetricScaleAnchor:
    """
    Estimate scale and translation to align SfM up-to-scale coords to LiDAR metric.

    Usage:
        anchor = MetricScaleAnchor()
        scale, offset = anchor.fit(lidar_points, sfm_points)
        aligned = anchor.apply(gaussian_positions, scale, offset)
    """

    def fit(
        self,
        lidar_points: np.ndarray,
        sfm_points: np.ndarray,
    ) -> tuple:
        """
        Args:
            lidar_points : (N, 3) metric ground truth from LiDAR
            sfm_points   : (N, 3) corresponding SfM / COLMAP up-to-scale points
        Returns:
            scale (float), offset (np.ndarray [3])
        """
        l = np.asarray(lidar_points, dtype=np.float64).reshape(-1, 3)
        s = np.asarray(sfm_points, dtype=np.float64).reshape(-1, 3)
        if l.shape != s.shape:
            n = min(l.shape[0], s.shape[0])
            l = l[:n]
            s = s[:n]
        if l.shape[0] == 0:
            return 1.0, np.zeros(3, dtype=np.float32)

        l_mean = l.mean(axis=0)
        s_mean = s.mean(axis=0)
        l_norm = np.linalg.norm(l - l_mean, axis=1)
        s_norm = np.linalg.norm(s - s_mean, axis=1)
        valid = s_norm > 1e-8
        if valid.sum() == 0:
            scale = 1.0
        else:
            scale = float(np.median(l_norm[valid] / s_norm[valid]))
        offset = l_mean - scale * s_mean
        return scale, offset.astype(np.float32)

    def apply(
        self,
        points: torch.Tensor,
        scale: float,
        offset: np.ndarray,
    ) -> torch.Tensor:
        """Apply scale + offset to bring points into metric world frame."""
        offset_t = torch.from_numpy(offset).float().to(points.device)
        return points * scale + offset_t
