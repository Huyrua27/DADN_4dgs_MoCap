"""
FPS profiling — ensure >80 FPS rendering target is met.
"""
import time
import torch
import numpy as np


def benchmark_fps(renderer, gaussians, test_poses, num_warmup: int = 10) -> dict:
    """
    Measure render FPS over a set of test camera poses.

    Args:
        renderer   : GSplatRenderer
        gaussians  : dict of Gaussian parameters
        test_poses : list of (4, 4) camera poses
        num_warmup : warmup iterations before timing
    Returns:
        {"fps_mean", "fps_min", "fps_max", "ms_mean"}
    """
    if not test_poses:
        return {"fps_mean": 0.0, "fps_min": 0.0, "fps_max": 0.0, "ms_mean": 0.0}

    K = torch.eye(3, dtype=torch.float32)
    for i in range(min(num_warmup, len(test_poses))):
        renderer.render(gaussians, test_poses[i], K)

    timings_ms = []
    for pose in test_poses:
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        renderer.render(gaussians, pose, K)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t1 = time.perf_counter()
        timings_ms.append((t1 - t0) * 1000.0)

    timings_ms = np.asarray(timings_ms, dtype=np.float64)
    fps = 1000.0 / np.maximum(timings_ms, 1e-8)
    return {
        "fps_mean": float(fps.mean()),
        "fps_min": float(fps.min()),
        "fps_max": float(fps.max()),
        "ms_mean": float(timings_ms.mean()),
    }
