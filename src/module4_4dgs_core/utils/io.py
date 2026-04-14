"""I/O helpers for Module 4 — save/load Gaussian checkpoints."""
import torch
from pathlib import Path


def save_gaussians(gaussians: dict, path: str):
    """Persist Gaussian parameters to disk as .pt file."""
    torch.save(gaussians, path)
    print(f"[4DGS] Saved Gaussians to {path}")


def load_gaussians(path: str) -> dict:
    """Load Gaussian parameters from .pt checkpoint."""
    return torch.load(path, map_location="cpu")
