"""L1 and SSIM losses for RGB supervision."""
import torch
import torch.nn.functional as F

try:
    from pytorch_msssim import ssim as _ssim
except Exception:  # pragma: no cover - optional dependency
    _ssim = None


def l1_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return F.l1_loss(pred, target)


def ssim_loss(pred: torch.Tensor, target: torch.Tensor, window_size: int = 11) -> torch.Tensor:
    """Differentiable SSIM loss (1 - SSIM)."""
    if _ssim is None:
        return torch.zeros((), device=pred.device, dtype=pred.dtype)

    if pred.dim() == 3:
        pred = pred.unsqueeze(0)
    if target.dim() == 3:
        target = target.unsqueeze(0)

    pred = pred.clamp(0.0, 1.0)
    target = target.clamp(0.0, 1.0)
    val = _ssim(pred, target, data_range=1.0, size_average=True, win_size=window_size)
    return 1.0 - val
