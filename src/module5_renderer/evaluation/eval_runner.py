"""
Full evaluation runner — render all test frames and compute all metrics.
"""
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from .metrics import compute_chamfer, compute_lpips, compute_psnr, compute_ssim


class EvalRunner:
    """
    Args:
        renderer    : GSplatRenderer instance
        test_frames : list of frame dicts from Module 1
        gaussians   : trained Gaussian model
    """

    def __init__(self, renderer, test_frames, gaussians):
        self.renderer = renderer
        self.test_frames = test_frames
        self.gaussians = gaussians

    def run(self) -> dict:
        """
        Render all test frames, compute PSNR/SSIM/LPIPS/Chamfer.
        Returns aggregate metrics dict.
        """
        psnr_vals, ssim_vals, lpips_vals, chamfer_vals = [], [], [], []

        for frame in self.test_frames:
            rendered = self.renderer.render(
                gaussians=self.gaussians,
                camera_pose=torch.from_numpy(frame["pose"]).float(),
                K=torch.from_numpy(frame["K"]).float(),
                timestamp=0.0,
            )

            pred = rendered["rgb"]
            if pred.dim() == 3 and pred.shape[-1] == 3:
                pred = pred.permute(2, 0, 1)

            gt_img = np.asarray(Image.open(frame["image_path"]).convert("RGB"), dtype=np.float32) / 255.0
            gt = torch.from_numpy(gt_img).permute(2, 0, 1)
            if pred.shape[-2:] != gt.shape[-2:]:
                pred = F.interpolate(pred.unsqueeze(0), size=gt.shape[-2:], mode="bilinear", align_corners=False).squeeze(0)

            psnr_vals.append(compute_psnr(pred, gt))
            ssim_vals.append(compute_ssim(pred, gt))
            lpips_vals.append(compute_lpips(pred, gt))
            chamfer_vals.append(compute_chamfer(self.gaussians["means"].detach().cpu().numpy(), frame["point_cloud"]))

        def _mean(xs):
            return float(np.mean(xs)) if xs else 0.0

        return {
            "num_frames": len(self.test_frames),
            "psnr": _mean(psnr_vals),
            "ssim": _mean(ssim_vals),
            "lpips": _mean(lpips_vals),
            "chamfer": _mean(chamfer_vals),
        }

    def save_report(self, metrics: dict, out_path: str):
        """Save evaluation results to JSON."""
        import json
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w") as f:
            json.dump(metrics, f, indent=2)
        print(f"[Eval] Report saved to {out_path}")
