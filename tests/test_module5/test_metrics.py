"""Tests for evaluation metrics."""
import torch
import numpy as np
from src.module5_renderer.evaluation.metrics import compute_psnr


def test_psnr_identical():
    """PSNR of identical images should be inf."""
    img = torch.rand(3, 64, 64)
    result = compute_psnr(img, img)
    assert result == float("inf")


def test_psnr_range():
    """PSNR of noisy images should be positive finite."""
    pred = torch.rand(3, 64, 64)
    target = torch.rand(3, 64, 64)
    result = compute_psnr(pred, target)
    assert result > 0
