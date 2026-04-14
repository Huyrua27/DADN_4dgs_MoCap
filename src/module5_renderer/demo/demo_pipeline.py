"""
End-to-end demo: load session → process → render free-viewpoint video.
"""
from pathlib import Path

import numpy as np
import torch

from src.module3_lidar_fusion.utils.io import load_calibrated_frames
from src.module4_4dgs_core.utils.io import load_gaussians
from src.module5_renderer.rasterizer.gsplat_renderer import GSplatRenderer

try:
    import imageio.v2 as imageio
except Exception:  # pragma: no cover - optional dependency
    imageio = None


def run_demo(session_dir: str, output_video: str = "outputs/demo.mp4"):
    """
    Full pipeline demo:
      1. Load calibrated frames (Module 1 output)
      2. Load skeleton trajectory (Module 2 output)
      3. Compute GCS + metric anchoring (Module 3)
      4. Load trained Gaussians (Module 4 checkpoint)
      5. Render free-viewpoint video (Module 5)
      6. Save to output_video
    """
    frames = load_calibrated_frames(session_dir)
    if not frames:
        raise ValueError(f"No frames found in: {session_dir}")

    ckpt = Path("outputs/checkpoints/latest.pt")
    if not ckpt.exists():
        def _iter_key(p: Path) -> int:
            try:
                return int(p.stem.split("_")[-1])
            except Exception:
                return -1

        all_ckpts = sorted(Path("outputs/checkpoints").glob("iter_*.pt"), key=_iter_key)
        if not all_ckpts:
            raise FileNotFoundError("No checkpoint found in outputs/checkpoints")
        ckpt = all_ckpts[-1]

    state = load_gaussians(str(ckpt))
    if "model_state" in state:
        means = state["model_state"]["means"]
        scales = state["model_state"]["scales"]
        rotations = state["model_state"]["rotations"]
        opacities = state["model_state"]["opacities"]
        sh_features = state["model_state"]["sh_features"]
        gaussians = {
            "means": means,
            "scales": scales,
            "rotations": rotations,
            "opacities": opacities,
            "sh_features": sh_features,
        }
    else:
        gaussians = state

    H, W = 720, 1280
    renderer = GSplatRenderer(image_height=H, image_width=W)

    base_pose = torch.from_numpy(np.asarray(frames[0]["pose"], dtype=np.float32))
    K = torch.from_numpy(np.asarray(frames[0]["K"], dtype=np.float32))

    orbit_frames = []
    num_frames = 120
    radius = 0.2
    with torch.no_grad():
        for i in range(num_frames):
            a = 2.0 * np.pi * i / num_frames
            pose = base_pose.clone()
            pose[0, 3] += float(radius * np.cos(a))
            pose[2, 3] += float(radius * np.sin(a))
            out = renderer.render(gaussians=gaussians, camera_pose=pose, K=K, timestamp=i / max(num_frames - 1, 1))
            rgb = (out["rgb"].detach().cpu().numpy().clip(0.0, 1.0) * 255.0).astype(np.uint8)
            orbit_frames.append(rgb)

    out_path = Path(output_video)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    saved_path = out_path
    if imageio is not None:
        imageio.mimsave(str(out_path), orbit_frames, fps=30)
    else:
        saved_path = out_path.with_suffix(".npy")
        np.save(str(saved_path), np.stack(orbit_frames, axis=0))
        print("[Demo] imageio not found, saved .npy frames instead of .mp4")
    print(f"[Demo] Saved demo output to {saved_path}")
