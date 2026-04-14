"""
Aggregate loss functions for 4DGS training.
Wraps Module 3 LiGSMLoss + optional regularizers.
"""
import torch
from src.module3_lidar_fusion import LiGSMLoss


def build_loss(config: dict) -> LiGSMLoss:
    return LiGSMLoss(
        lambda_depth=config.get("lambda_depth", 0.1),
        lambda_rgb=config.get("lambda_rgb", 1.0),
    )
