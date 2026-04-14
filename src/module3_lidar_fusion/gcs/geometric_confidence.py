"""
Geometric Confidence Score (GCS) — per-Gaussian reliability from LiDAR.
Reference: GeomGS paper.
"""
import torch

from .lidar_utils import compute_nearest_distances


class GeometricConfidenceScore:
    """
    Score each Gaussian based on distance to nearest LiDAR point.
    High score = Gaussian well-supported by LiDAR geometry.

    Args:
        sigma     : bandwidth for Gaussian confidence falloff
        threshold : max distance (meters) to consider a Gaussian reliable
    """

    def __init__(self, sigma: float = 0.05, threshold: float = 0.3):
        self.sigma = sigma
        self.threshold = threshold

    def compute(
        self,
        gaussian_positions: torch.Tensor,
        lidar_points: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            gaussian_positions : (N, 3) Gaussian means in world frame
            lidar_points       : (M, 3) LiDAR point cloud in world frame
        Returns:
            scores : (N,) float32 in [0, 1]
        """
        if gaussian_positions.numel() == 0:
            return torch.zeros((0,), dtype=torch.float32, device=gaussian_positions.device)
        if lidar_points.numel() == 0:
            return torch.zeros((gaussian_positions.shape[0],), dtype=torch.float32, device=gaussian_positions.device)

        dists_np = compute_nearest_distances(
            gaussian_positions.detach().cpu().numpy(),
            lidar_points.detach().cpu().numpy(),
        )
        dists = torch.from_numpy(dists_np).to(gaussian_positions.device)

        sigma = max(float(self.sigma), 1e-6)
        conf = torch.exp(-0.5 * (dists / sigma) ** 2)
        conf = torch.where(dists <= self.threshold, conf, torch.zeros_like(conf))
        return conf.clamp(0.0, 1.0).float()

    def filter_unreliable(self, gaussians, scores: torch.Tensor, min_score: float = 0.1):
        """
        Remove Gaussians with score below threshold.

        Returns:
            filtered_gaussians, keep_mask (bool tensor)
        """
        keep = scores >= min_score
        return gaussians[keep], keep
