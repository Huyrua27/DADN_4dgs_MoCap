"""
MLP Deformation Field — predicts per-Gaussian delta from HexPlane features.
Reference: HUST 4DGaussians deformation network.
"""
import torch
import torch.nn as nn


class DeformationMLP(nn.Module):
    """
    Predict deformation offsets (delta_pos, delta_rot, delta_scale)
    for each Gaussian at each timestep, conditioned on HexPlane features.

    Args:
        feature_dim : input feature dimension (from HexPlane)
        hidden_dim  : hidden layer width
    """

    def __init__(self, feature_dim: int = 32, hidden_dim: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.head_pos   = nn.Linear(hidden_dim, 3)   # delta position
        self.head_rot   = nn.Linear(hidden_dim, 4)   # delta quaternion
        self.head_scale = nn.Linear(hidden_dim, 3)   # delta log-scale

    def forward(self, features: torch.Tensor) -> dict:
        """
        Args:
            features : (N, feature_dim) from HexPlane.query()
        Returns:
            {delta_pos, delta_rot, delta_scale} each (N, *)
        """
        h = self.net(features)
        return {
            "delta_pos":   self.head_pos(h),
            "delta_rot":   self.head_rot(h),
            "delta_scale": self.head_scale(h),
        }
