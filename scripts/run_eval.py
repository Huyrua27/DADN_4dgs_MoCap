"""
Entry point: evaluate trained 4DGS model.

Usage:
    python scripts/run_eval.py --checkpoint outputs/checkpoints/iter_30000.pt
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from src.module5_renderer import GSplatRenderer
from src.module5_renderer.evaluation.eval_runner import EvalRunner
from src.module3_lidar_fusion.utils.io import load_calibrated_frames


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--session", required=True)
    parser.add_argument("--output", default="outputs/eval/results.json")
    args = parser.parse_args()

    print(f"[Eval] Running evaluation — checkpoint: {args.checkpoint}")
    ckpt = torch.load(args.checkpoint, map_location="cpu")
    if "model_state" in ckpt:
        gaussians = {
            "means": ckpt["model_state"]["means"],
            "scales": ckpt["model_state"]["scales"],
            "rotations": ckpt["model_state"]["rotations"],
            "opacities": ckpt["model_state"]["opacities"],
            "sh_features": ckpt["model_state"]["sh_features"],
        }
    else:
        gaussians = ckpt

    frames = load_calibrated_frames(args.session)
    renderer = GSplatRenderer()
    runner = EvalRunner(renderer=renderer, test_frames=frames, gaussians=gaussians)
    metrics = runner.run()
    runner.save_report(metrics, args.output)
    print("[Eval] Metrics:", metrics)


if __name__ == "__main__":
    main()
