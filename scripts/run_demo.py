"""
Entry point: run end-to-end demo and export free-viewpoint video.

Usage:
    python scripts/run_demo.py --session data/processed/session_001
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.module5_renderer.demo.demo_pipeline import run_demo


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--session", required=True)
    parser.add_argument("--output", default="outputs/demo.mp4")
    args = parser.parse_args()

    run_demo(session_dir=args.session, output_video=args.output)


if __name__ == "__main__":
    main()
