"""
4DGS Training Loop — main training entry point for Sprint 1.
Combines photometric loss + LiDAR depth supervision from Module 3.
"""
import numpy as np
import torch
import yaml
from PIL import Image
from pathlib import Path
import torch.nn.functional as F

from src.module4_4dgs_core.gaussian_init.initializer import GaussianInitializer
from src.module4_4dgs_core.gaussian_init.gaussian_model import GaussianModel
from src.module4_4dgs_core.training.losses import build_loss
from src.module5_renderer.rasterizer.gsplat_renderer import GSplatRenderer


class Trainer4DGS:
    """
    Main training coordinator.

    Args:
        config_path : path to configs/train_config.yaml
    """

    def __init__(self, config_path: str = "configs/train_config.yaml"):
        self.config_path = config_path
        self.config = self._load_config(config_path)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.gaussian_model = None
        self.optimizer = None
        self.loss_fn = None
        self.renderer = None
        self.frames = []

    def _load_config(self, path: str) -> dict:
        with open(path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f)

    def setup(self, calibrated_frames, skeleton_trajectory):
        """
        Initialize Gaussians, bind to skeleton, set up optimizer.

        Args:
            calibrated_frames    : output from Module 1
            skeleton_trajectory  : output from Module 2
        """
        del skeleton_trajectory
        if not calibrated_frames:
            raise ValueError("calibrated_frames is empty")

        init_cfg = self.config.get("gaussian_init", {})
        initializer = GaussianInitializer(
            num_random_fill=init_cfg.get("num_random_fill", 5000),
            init_scale=init_cfg.get("init_scale", 0.01),
            init_opacity=init_cfg.get("init_opacity", 0.8),
        )

        seed_pts = calibrated_frames[0]["point_cloud"]
        g = initializer.from_point_cloud(seed_pts)

        num_gaussians = int(g["means"].shape[0])
        self.gaussian_model = GaussianModel(num_gaussians=num_gaussians).to(self.device)
        with torch.no_grad():
            self.gaussian_model.means.copy_(g["means"].to(self.device))
            self.gaussian_model.scales.copy_(g["scales"].to(self.device))
            self.gaussian_model.rotations.copy_(g["rotations"].to(self.device))
            self.gaussian_model.opacities.copy_(g["opacities"].to(self.device))
            self.gaussian_model.sh_features.zero_()

        self.loss_fn = build_loss(self.config.get("loss", {})).to(self.device)
        lr = float(self.config.get("training", {}).get("learning_rate", 1e-3))
        self.optimizer = torch.optim.Adam(self.gaussian_model.parameters(), lr=lr)

        ren_cfg = self.config.get("data", {})
        self.renderer = GSplatRenderer(
            image_height=int(ren_cfg.get("image_height", 720)),
            image_width=int(ren_cfg.get("image_width", 1280)),
            sh_degree=3,
        )
        self.frames = calibrated_frames

    def train_step(self, frame_data: dict) -> dict:
        """
        Single iteration: render → compute loss → backprop.

        Returns:
            loss_dict: {total, loss_rgb, loss_depth}
        """
        self.optimizer.zero_grad()

        gaussians = {
            "means": self.gaussian_model.means,
            "scales": self.gaussian_model.scales,
            "rotations": self.gaussian_model.rotations,
            "opacities": self.gaussian_model.opacities,
            "sh_features": self.gaussian_model.sh_features,
        }

        rendered = self.renderer.render(
            gaussians=gaussians,
            camera_pose=frame_data["pose"].to(self.device),
            K=frame_data["K"].to(self.device),
            timestamp=0.0,
        )

        gt_rgb = frame_data["image"].to(self.device)
        pred_rgb = rendered["rgb"]
        if pred_rgb.dim() == 3 and pred_rgb.shape[-1] == 3:
            pred_rgb = pred_rgb.permute(2, 0, 1)
        if pred_rgb.shape[-2:] != gt_rgb.shape[-2:]:
            pred_rgb = F.interpolate(pred_rgb.unsqueeze(0), size=gt_rgb.shape[-2:], mode="bilinear", align_corners=False).squeeze(0)

        gt_depth = frame_data["depth"].to(self.device).squeeze(0)
        pred_depth = rendered["depth"]
        if pred_depth.shape != gt_depth.shape:
            pred_depth = F.interpolate(pred_depth.unsqueeze(0).unsqueeze(0), size=gt_depth.shape, mode="bilinear", align_corners=False).squeeze(0).squeeze(0)
        mask = gt_depth > 0

        total, sub = self.loss_fn(pred_rgb, gt_rgb, pred_depth, gt_depth, mask)
        total.backward()
        self.optimizer.step()

        return {
            "total": float(total.item()),
            "loss_rgb": float(sub["loss_rgb"]),
            "loss_depth": float(sub["loss_depth"]),
        }

    def _load_frame_tensor_data(self, frame: dict) -> dict:
        rgb = np.asarray(Image.open(frame["image_path"]).convert("RGB"), dtype=np.float32) / 255.0
        if frame["depth_path"]:
            depth = np.asarray(Image.open(frame["depth_path"]), dtype=np.float32)
            if depth.max() > 255:
                depth = depth / 1000.0
            else:
                depth = depth / (depth.max() + 1e-8)
        else:
            depth = np.zeros((rgb.shape[0], rgb.shape[1]), dtype=np.float32)

        return {
            "image": torch.from_numpy(rgb).permute(2, 0, 1),
            "depth": torch.from_numpy(depth).unsqueeze(0),
            "K": torch.from_numpy(frame["K"]).float(),
            "pose": torch.from_numpy(frame["pose"]).float(),
        }

    def train(self, num_iterations: int = 30_000):
        """Full training loop with densification and logging."""
        if self.gaussian_model is None or not self.frames:
            raise RuntimeError("Call setup() before train().")

        log_interval = int(self.config.get("logging", {}).get("log_interval", 100))
        for it in range(1, num_iterations + 1):
            frame = self.frames[(it - 1) % len(self.frames)]
            sample = self._load_frame_tensor_data(frame)
            out = self.train_step(sample)
            if it % log_interval == 0:
                print(f"[Train] iter={it} total={out['total']:.5f} rgb={out['loss_rgb']:.5f} depth={out['loss_depth']:.5f}")

        save_dir = Path(self.config.get("logging", {}).get("output_dir", "outputs/checkpoints"))
        save_dir.mkdir(parents=True, exist_ok=True)
        self.save_checkpoint(str(save_dir / f"iter_{num_iterations}.pt"))

    def save_checkpoint(self, path: str):
        """Save model weights and training state."""
        if self.gaussian_model is None:
            raise RuntimeError("No model to save")
        ckpt = {
            "model_state": self.gaussian_model.state_dict(),
            "num_gaussians": self.gaussian_model.num_gaussians,
            "config": self.config,
        }
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save(ckpt, path)
        print(f"[Train] Saved checkpoint: {path}")

    def load_checkpoint(self, path: str):
        """Resume training from checkpoint."""
        ckpt = torch.load(path, map_location=self.device)
        num_gaussians = int(ckpt["num_gaussians"])
        self.gaussian_model = GaussianModel(num_gaussians=num_gaussians).to(self.device)
        self.gaussian_model.load_state_dict(ckpt["model_state"])
        lr = float(self.config.get("training", {}).get("learning_rate", 1e-3))
        self.optimizer = torch.optim.Adam(self.gaussian_model.parameters(), lr=lr)
        self.loss_fn = build_loss(self.config.get("loss", {})).to(self.device)
        print(f"[Train] Loaded checkpoint: {path}")
