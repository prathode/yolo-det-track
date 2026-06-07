"""
Backward-compatible wrapper for the evaluation pipeline.
"""

from __future__ import annotations

import logging
import sys

from amr_perception.evaluation import evaluate_baseline_tracking
from amr_perception.utils import setup_logging

setup_logging(log_level="INFO")
logger = logging.getLogger(__name__)


def main() -> int:
    evaluate_baseline_tracking(
        video_path="videos/busy_street.mp4",
        model_name="yolo26s.pt",
        model_path="models/checkpoints",
        tracker_config="configs/bytetrack.yaml",
        output_dir="results/evaluation",
        frame_limit=500,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
