"""
Evaluation metrics for Sprint 1:
  - Image quality : PSNR, SSIM, LPIPS
  - Geometry      : Chamfer Distance vs LiDAR ground truth
"""
import torch
import numpy as np
from scipy.spatial import cKDTree

try:
    from pytorch_msssim import ssim as _ssim
except Exception:  # pragma: no cover - optional dependency
    _ssim = None

try:
    import lpips as _lpips
except Exception:  # pragma: no cover - optional dependency
    _lpips = None

_LPIPS_MODEL = None


def compute_psnr(pred: torch.Tensor, target: torch.Tensor) -> float:
    """Peak Signal-to-Noise Ratio. Higher = better."""
    mse = torch.mean((pred - target) ** 2).item()
    if mse == 0:
        return float("inf")
    return 20 * np.log10(1.0 / np.sqrt(mse))


def compute_ssim(pred: torch.Tensor, target: torch.Tensor) -> float:
    """Structural Similarity Index."""
    if _ssim is None:
        return 0.0
    if pred.dim() == 3:
        pred = pred.unsqueeze(0)
    if target.dim() == 3:
        target = target.unsqueeze(0)
    pred = pred.clamp(0.0, 1.0)
    target = target.clamp(0.0, 1.0)
    return float(_ssim(pred, target, data_range=1.0, size_average=True).item())


def compute_lpips(pred: torch.Tensor, target: torch.Tensor) -> float:
    """Learned Perceptual Image Patch Similarity."""
    global _LPIPS_MODEL
    if _lpips is None:
        return 0.0
    if _LPIPS_MODEL is None:
        _LPIPS_MODEL = _lpips.LPIPS(net="alex")
    model = _LPIPS_MODEL
    if pred.dim() == 3:
        pred = pred.unsqueeze(0)
    if target.dim() == 3:
        target = target.unsqueeze(0)
    # LPIPS expects [-1, 1]
    pred = pred.clamp(0.0, 1.0) * 2.0 - 1.0
    target = target.clamp(0.0, 1.0) * 2.0 - 1.0
    with torch.no_grad():
        return float(model(pred, target).mean().item())


def compute_chamfer(pred_pts: np.ndarray, gt_pts: np.ndarray) -> float:
    """
    Chamfer Distance between predicted and LiDAR ground truth point clouds.
    Used for geometric accuracy evaluation (target: 1-3 cm).
    """
    p = np.asarray(pred_pts, dtype=np.float32).reshape(-1, 3)
    g = np.asarray(gt_pts, dtype=np.float32).reshape(-1, 3)
    if p.shape[0] == 0 or g.shape[0] == 0:
        return float("inf")

    t_pg = cKDTree(g)
    d_pg, _ = t_pg.query(p, k=1)

    t_gp = cKDTree(p)
    d_gp, _ = t_gp.query(g, k=1)
    return float((d_pg.mean() + d_gp.mean()) * 0.5)
