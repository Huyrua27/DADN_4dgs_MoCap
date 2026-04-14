"""
HexPlane 4D Representation — 6 feature planes for space-time encoding.
Reference: HUST/Huawei 4DGaussians paper.

HexPlane decomposes a 4D (x,y,z,t) feature volume into 6 axis-aligned
2D planes: XY, XZ, YZ, XT, YT, ZT — efficient and differentiable.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class HexPlane(nn.Module):
    """
    Args:
        resolution : spatial grid resolution
        t_resolution : temporal grid resolution
        feature_dim : feature channels per plane
    """

    def __init__(
        self,
        resolution: int = 128,
        t_resolution: int = 64,
        feature_dim: int = 32,
    ):
        super().__init__()
        R, T, F = resolution, t_resolution, feature_dim
        # 3 spatial planes + 3 spatio-temporal planes
        self.plane_XY = nn.Parameter(torch.randn(1, F, R, R) * 0.01)
        self.plane_XZ = nn.Parameter(torch.randn(1, F, R, R) * 0.01)
        self.plane_YZ = nn.Parameter(torch.randn(1, F, R, R) * 0.01)
        self.plane_XT = nn.Parameter(torch.randn(1, F, R, T) * 0.01)
        self.plane_YT = nn.Parameter(torch.randn(1, F, R, T) * 0.01)
        self.plane_ZT = nn.Parameter(torch.randn(1, F, R, T) * 0.01)

    def query(self, positions: torch.Tensor, times: torch.Tensor) -> torch.Tensor:
        """
        Bilinearly sample all 6 planes and fuse features.

        Args:
            positions : (N, 3) normalized to [-1, 1]
            times     : (N, 1) normalized to [-1, 1]
        Returns:
            features  : (N, feature_dim)
        """
        x = positions[:, 0:1]
        y = positions[:, 1:2]
        z = positions[:, 2:3]
        t = times.reshape(-1, 1)

        def sample_plane(plane: torch.Tensor, c0: torch.Tensor, c1: torch.Tensor) -> torch.Tensor:
            grid = torch.stack([c0, c1], dim=-1).unsqueeze(0).unsqueeze(2)
            feat = F.grid_sample(plane, grid, mode="bilinear", align_corners=True)
            return feat.squeeze(0).squeeze(-1).transpose(0, 1)

        f_xy = sample_plane(self.plane_XY, x, y)
        f_xz = sample_plane(self.plane_XZ, x, z)
        f_yz = sample_plane(self.plane_YZ, y, z)
        f_xt = sample_plane(self.plane_XT, x, t)
        f_yt = sample_plane(self.plane_YT, y, t)
        f_zt = sample_plane(self.plane_ZT, z, t)

        return (f_xy * f_xt + f_xz * f_yt + f_yz * f_zt) / 3.0
