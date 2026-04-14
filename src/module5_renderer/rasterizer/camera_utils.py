"""Camera projection utilities for Gaussian rasterizer."""
import torch
import numpy as np


def build_projection_matrix(K: np.ndarray, H: int, W: int, near: float = 0.01, far: float = 100.0) -> torch.Tensor:
    """Construct OpenGL-style projection matrix from intrinsics."""
    fx = float(K[0, 0])
    fy = float(K[1, 1])
    cx = float(K[0, 2])
    cy = float(K[1, 2])

    P = np.zeros((4, 4), dtype=np.float32)
    P[0, 0] = 2.0 * fx / max(float(W), 1.0)
    P[1, 1] = 2.0 * fy / max(float(H), 1.0)
    P[0, 2] = 1.0 - 2.0 * cx / max(float(W), 1.0)
    P[1, 2] = 2.0 * cy / max(float(H), 1.0) - 1.0
    P[2, 2] = -(far + near) / (far - near)
    P[2, 3] = -2.0 * far * near / (far - near)
    P[3, 2] = -1.0
    return torch.from_numpy(P)


def world_to_camera(points: torch.Tensor, pose: torch.Tensor) -> torch.Tensor:
    """Transform (N, 3) world points to camera frame using pose (4, 4)."""
    R = pose[:3, :3]
    t = pose[:3, 3:]
    return (R @ points.T + t).T
