"""
LiGSM Joint Loss — Photometric (RGB) + LiDAR depth supervision.
Reference: LiGSM paper
"""
import torch
import torch.nn as nn

from .depth_supervision import sparse_depth_loss
from .photometric import l1_loss, ssim_loss


class LiGSMLoss(nn.Module):
    """
    Combine photometric loss and LiDAR depth loss.

    Args:
        lambda_depth (float): weight for depth supervision term
        lambda_rgb   (float): weight for photometric term
    """

    def __init__(self, lambda_depth: float = 0.1, lambda_rgb: float = 1.0):
        super().__init__()
        self.lambda_depth = lambda_depth
        self.lambda_rgb = lambda_rgb

    def photometric_loss(self, rendered_rgb: torch.Tensor, gt_rgb: torch.Tensor) -> torch.Tensor:
        """L1 + SSIM photometric loss."""
        loss_l1 = l1_loss(rendered_rgb, gt_rgb)
        loss_ssim = ssim_loss(rendered_rgb, gt_rgb)
        return 0.8 * loss_l1 + 0.2 * loss_ssim

    def depth_loss(
        self,
        rendered_depth: torch.Tensor,
        lidar_depth: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        """Masked L1 loss between rendered depth and sparse LiDAR."""
        if mask.sum() == 0:
            return torch.zeros((), device=rendered_depth.device, dtype=rendered_depth.dtype)
        return sparse_depth_loss(rendered_depth, lidar_depth, mask)

    def forward(self, rendered_rgb, gt_rgb, rendered_depth, lidar_depth, lidar_mask):
        loss_rgb = self.photometric_loss(rendered_rgb, gt_rgb)
        loss_depth = self.depth_loss(rendered_depth, lidar_depth, lidar_mask)
        total = self.lambda_rgb * loss_rgb + self.lambda_depth * loss_depth
        return total, {"loss_rgb": loss_rgb.item(), "loss_depth": loss_depth.item()}
