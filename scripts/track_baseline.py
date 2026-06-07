"""
Backward-compatible wrapper for the TrackingPipeline.

Exposes the same API as the original scripts/track_baseline.py
while delegating to the refactored package modules.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from amr_percenception.tracking import run_tracking_baseline
from amr_perception.utils import setup_logging

setup_logging(log_level="INFO")
logger = logging.getLogger(__name__)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run baseline object tracking with YOLO + ByteTrack"
    )
    parser.add_argument("video", nargs="?", default="../videos/busy_street.mp4", help="Input video path")
    parser.add_argument("--model", default="yolo26s.pt")
    parser.add_argument("--tracker", default="configs/bytetrack.yaml")
    parser.add_argument("--output-dir", default="results/baseline")
    parser.add_argument("--model-dir", default="models/checkpoints")
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.7)
    parser.add_argument("--save-video", action="store_true")
    parser.add_argument("--log-level", default="INFO")

    args = parser.parse_args()
    setup_logging(log_level=args.log_level)

    run_tracking_baseline(
        video_path=args.video,
        model_name=args.model,
        tracker_config=args.tracker,
        output_dir=args.output_dir,
        model_dir=args.model_dir,
        conf_threshold=args.conf,
        iou_threshold=args.iou,
        save_video=args.save_video,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
