"""Skeleton helper utilities: joint hierarchy, FK, rest pose."""
import numpy as np


SMPL_JOINT_NAMES = [
    "pelvis", "l_hip", "r_hip", "spine1",
    "l_knee", "r_knee", "spine2",
    "l_ankle", "r_ankle", "spine3",
    "l_foot", "r_foot", "neck",
    "l_collar", "r_collar", "head",
    "l_shoulder", "r_shoulder",
    "l_elbow", "r_elbow",
    "l_wrist", "r_wrist",
    "l_hand", "r_hand",
]

SMPL_PARENTS = np.array([
    -1, 0, 0, 0,
    1, 2, 3,
    4, 5, 6,
    7, 8, 9,
    12, 12, 12,
    13, 14,
    16, 17,
    18, 19,
    20, 21,
], dtype=np.int32)


def _axis_angle_to_rot(axis_angle: np.ndarray) -> np.ndarray:
    theta = np.linalg.norm(axis_angle)
    if theta < 1e-8:
        return np.eye(3, dtype=np.float32)
    a = axis_angle / theta
    x, y, z = a
    K = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]], dtype=np.float32)
    R = np.eye(3, dtype=np.float32) + np.sin(theta) * K + (1 - np.cos(theta)) * (K @ K)
    return R.astype(np.float32)


def forward_kinematics(thetas: np.ndarray, rest_joints: np.ndarray) -> np.ndarray:
    """
    Compute global joint transforms from local pose parameters.

    Args:
        thetas      : (24, 3) axis-angle per joint
        rest_joints : (24, 3) rest-pose joint positions
    Returns:
        transforms : (24, 4, 4) global bone transforms
    """
    thetas = np.asarray(thetas, dtype=np.float32).reshape(24, 3)
    rest_joints = np.asarray(rest_joints, dtype=np.float32).reshape(24, 3)

    T = np.repeat(np.eye(4, dtype=np.float32)[None, ...], 24, axis=0)
    for j in range(24):
        local = np.eye(4, dtype=np.float32)
        local[:3, :3] = _axis_angle_to_rot(thetas[j])
        p = SMPL_PARENTS[j]
        if p < 0:
            local[:3, 3] = rest_joints[j]
            T[j] = local
        else:
            local[:3, 3] = rest_joints[j] - rest_joints[p]
            T[j] = T[p] @ local
    return T
