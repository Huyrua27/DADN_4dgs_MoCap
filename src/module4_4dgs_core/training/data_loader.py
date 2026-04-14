"""
DataLoader for 4DGS training — reads Module 1 + Module 2 outputs.
"""
import numpy as np
from pathlib import Path
from PIL import Image
import torch
from torch.utils.data import Dataset

from src.module3_lidar_fusion.utils.io import load_calibrated_frames
from src.module4_4dgs_core.binding.skeleton_utils import forward_kinematics


class FourDGSDataset(Dataset):
    """
    Iterate over frames of a capture session.

    Each item:
        image          : (3, H, W) float32 normalized
        depth          : (1, H, W) float32 meters
        K              : (3, 3) intrinsics
        pose           : (4, 4) extrinsics
        lidar_points   : (N, 3) world-frame point cloud
        bone_transforms: (24, 4, 4) per-bone transforms
        lbs_weights    : (V, 24) skinning weights
    """

    def __init__(self, session_dir: str, split: str = "train"):
        self.session_dir = session_dir
        self.split = split
        self.frames = load_calibrated_frames(session_dir)

        if split in {"train", "val", "test"} and len(self.frames) > 1:
            n = len(self.frames)
            n_train = max(1, int(0.9 * n))
            if split == "train":
                self.frames = self.frames[:n_train]
            elif split == "val":
                self.frames = self.frames[n_train:]
            else:
                self.frames = self.frames[n_train:]

        self.frame_ids = [f["frame_id"] for f in self.frames]

    def __len__(self):
        return len(self.frame_ids)

    def __getitem__(self, idx):
        frame = self.frames[idx]
        img = np.asarray(Image.open(frame["image_path"]).convert("RGB"), dtype=np.float32) / 255.0
        image = torch.from_numpy(img).permute(2, 0, 1)

        if frame["depth_path"] is not None:
            depth_raw = np.asarray(Image.open(frame["depth_path"]), dtype=np.float32)
            if depth_raw.max() > 255:
                depth_raw = depth_raw / 1000.0
            else:
                depth_raw = depth_raw / (depth_raw.max() + 1e-8)
        else:
            depth_raw = np.zeros((img.shape[0], img.shape[1]), dtype=np.float32)
        depth = torch.from_numpy(depth_raw).unsqueeze(0)

        K = torch.from_numpy(np.asarray(frame["K"], dtype=np.float32))
        pose = torch.from_numpy(np.asarray(frame["pose"], dtype=np.float32))
        lidar_points = torch.from_numpy(np.asarray(frame["point_cloud"], dtype=np.float32))

        stem = Path(frame["image_path"]).stem
        smpl_path = Path(self.session_dir) / "smpl_pred" / f"{stem}_png.npz"

        if smpl_path.exists():
            obj = np.load(smpl_path, allow_pickle=True)["results"].item()
            poses = np.asarray(obj.get("poses", np.zeros((24, 3), dtype=np.float32))).reshape(24, 3)
            verts = np.asarray(obj.get("verts", np.zeros((6890, 3), dtype=np.float32)), dtype=np.float32).reshape(-1, 3)
            j3d = np.asarray(obj.get("j3d_smpl24", np.zeros((24, 3), dtype=np.float32)), dtype=np.float32).reshape(24, 3)
            bone_transforms = torch.from_numpy(forward_kinematics(poses, j3d)).float()

            w_path = Path(self.session_dir) / "lbs_weights.npy"
            if w_path.exists():
                lbs_weights = torch.from_numpy(np.asarray(np.load(w_path), dtype=np.float32))
            else:
                lbs_weights = torch.full((verts.shape[0], 24), 1.0 / 24.0, dtype=torch.float32)
        else:
            bone_transforms = torch.eye(4, dtype=torch.float32).unsqueeze(0).repeat(24, 1, 1)
            lbs_weights = torch.full((6890, 24), 1.0 / 24.0, dtype=torch.float32)

        return {
            "image": image,
            "depth": depth,
            "K": K,
            "pose": pose,
            "lidar_points": lidar_points,
            "bone_transforms": bone_transforms,
            "lbs_weights": lbs_weights,
        }
