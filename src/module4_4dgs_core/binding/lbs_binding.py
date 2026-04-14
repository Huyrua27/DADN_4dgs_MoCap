"""
4D Gaussian Binding — attach Gaussians to skeleton joints via LBS.
Inputs: bone_transforms + lbs_weights from Module 2.
"""
import torch


class LBSBinding:
    """
    Bind each Gaussian to skeleton bones using Linear Blend Skinning weights.

    The binding maps each Gaussian to a weighted combination of bone transforms,
    so Gaussians deform naturally when the skeleton moves.

    Args:
        num_joints : number of skeleton joints (SMPL = 24)
    """

    def __init__(self, num_joints: int = 24):
        self.num_joints = num_joints

    def assign_weights(
        self,
        gaussian_positions: torch.Tensor,
        smpl_vertices: torch.Tensor,
        lbs_weights: torch.Tensor,
    ) -> torch.Tensor:
        """
        Propagate SMPL LBS weights to nearest Gaussians.

        Args:
            gaussian_positions : (N, 3)
            smpl_vertices      : (V, 3) SMPL mesh vertices
            lbs_weights        : (V, J) skinning weights from Module 2
        Returns:
            gaussian_weights   : (N, J) skinning weights per Gaussian
        """
        if smpl_vertices.numel() == 0 or lbs_weights.numel() == 0:
            n = gaussian_positions.shape[0]
            return torch.full(
                (n, self.num_joints),
                1.0 / float(self.num_joints),
                device=gaussian_positions.device,
                dtype=gaussian_positions.dtype,
            )

        d = torch.cdist(gaussian_positions, smpl_vertices)
        nn_idx = torch.argmin(d, dim=1)
        gw = lbs_weights[nn_idx]
        return gw / (gw.sum(dim=1, keepdim=True) + 1e-8)

    def deform(
        self,
        gaussian_positions: torch.Tensor,
        gaussian_weights: torch.Tensor,
        bone_transforms: torch.Tensor,
    ) -> torch.Tensor:
        """
        Apply LBS deformation to Gaussians for a given pose.

        Args:
            gaussian_positions : (N, 3) rest-pose positions
            gaussian_weights   : (N, J) skinning weights
            bone_transforms    : (J, 4, 4) per-bone world transforms
        Returns:
            deformed_positions : (N, 3)
        """
        n = gaussian_positions.shape[0]
        ones = torch.ones((n, 1), device=gaussian_positions.device, dtype=gaussian_positions.dtype)
        p_h = torch.cat([gaussian_positions, ones], dim=1)

        transformed = torch.einsum("jxy,ny->njx", bone_transforms, p_h)
        blended = torch.einsum("nj,njx->nx", gaussian_weights, transformed)
        w = blended[:, 3:].clamp_min(1e-8)
        return blended[:, :3] / w
