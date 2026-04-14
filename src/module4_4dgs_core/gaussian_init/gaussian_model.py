"""
Core 4D Gaussian data structure — stores and manages all Gaussian parameters.
"""
import torch
import torch.nn as nn


class GaussianModel(nn.Module):
    """
    4D Gaussian model: each Gaussian has spatial + temporal attributes.

    Attributes (all learnable nn.Parameters):
        means       : (N, 3) positions in world frame
        scales      : (N, 3) log-scale per axis
        rotations   : (N, 4) unit quaternion
        opacities   : (N, 1) logit opacity
        sh_features : (N, D) spherical harmonics color features
    """

    def __init__(self, num_gaussians: int, sh_degree: int = 3):
        super().__init__()
        self.num_gaussians = num_gaussians
        D = (sh_degree + 1) ** 2 * 3  # SH feature dim
        self.means      = nn.Parameter(torch.zeros(num_gaussians, 3))
        self.scales     = nn.Parameter(torch.zeros(num_gaussians, 3))
        self.rotations  = nn.Parameter(torch.zeros(num_gaussians, 4))
        self.opacities  = nn.Parameter(torch.zeros(num_gaussians, 1))
        self.sh_features = nn.Parameter(torch.zeros(num_gaussians, D))

    def get_covariance(self) -> torch.Tensor:
        """Compute 3D covariance matrices from scale + rotation."""
        q = self.rotations
        q = q / (q.norm(dim=-1, keepdim=True) + 1e-8)
        w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]

        R = torch.stack(
            [
                torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], dim=-1),
                torch.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], dim=-1),
                torch.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], dim=-1),
            ],
            dim=1,
        )
        s2 = torch.exp(self.scales) ** 2
        S = torch.diag_embed(s2)
        return R @ S @ R.transpose(1, 2)

    def densify_and_prune(self, grad_threshold: float, min_opacity: float):
        """Adaptive density control: currently only transparent-prune for stability."""
        del grad_threshold
        keep = torch.sigmoid(self.opacities.squeeze(-1)) >= min_opacity
        if torch.all(keep):
            return

        self.means = nn.Parameter(self.means.detach()[keep])
        self.scales = nn.Parameter(self.scales.detach()[keep])
        self.rotations = nn.Parameter(self.rotations.detach()[keep])
        self.opacities = nn.Parameter(self.opacities.detach()[keep])
        self.sh_features = nn.Parameter(self.sh_features.detach()[keep])
        self.num_gaussians = int(keep.sum().item())
