"""Depth supervision utilities — LiDAR sparse depth to Gaussian depth."""
import torch


def sparse_depth_loss(
    rendered_depth: torch.Tensor,
    lidar_depth: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    """
    L1 loss at valid LiDAR pixels only.

    Args:
        rendered_depth : (H, W) float32
        lidar_depth    : (H, W) float32, 0 where no measurement
        mask           : (H, W) bool, True where LiDAR valid
    """
    diff = torch.abs(rendered_depth[mask] - lidar_depth[mask])
    return diff.mean()
