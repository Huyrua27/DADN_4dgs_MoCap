"""
Entry point: run 4DGS training for Sprint 1.

Usage:
    python scripts/run_training.py --session data/processed/session_001 --config configs/train_config.yaml
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.module4_4dgs_core import Trainer4DGS
from src.module3_lidar_fusion.utils.io import load_calibrated_frames


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--session", required=True, help="Path to processed session dir")
    parser.add_argument("--config", default="configs/train_config.yaml")
    parser.add_argument("--iterations", type=int, default=100)
    args = parser.parse_args()

    print(f"[Train] Starting 4DGS training — session: {args.session}")
    trainer = Trainer4DGS(config_path=args.config)
    calibrated_frames = load_calibrated_frames(args.session)
    skeleton_trajectory = None
    trainer.setup(calibrated_frames, skeleton_trajectory)
    trainer.train(num_iterations=args.iterations)


if __name__ == "__main__":
    main()
