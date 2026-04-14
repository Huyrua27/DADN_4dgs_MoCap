"""Floor plane detection and z-axis alignment using LiDAR."""
import numpy as np


def fit_ground_plane(lidar_points: np.ndarray, max_iter: int = 1000) -> tuple:
    """
    RANSAC-based ground plane estimation.

    Returns:
        normal (np.ndarray [3]), plane_offset (float)
    TODO: implement RANSAC plane fitting
    """
    raise NotImplementedError


def align_up_axis(points: np.ndarray, ground_normal: np.ndarray) -> np.ndarray:
    """
    Rotate point cloud so that ground_normal aligns with world +Y.
    Prevents footskate by ensuring consistent floor level.
    """
    raise NotImplementedError
