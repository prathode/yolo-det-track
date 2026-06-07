"""
Command-line interface for AMR Perception pipeline.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import List, Optional

from amr_perception.tracking import run_tracking_baseline
from amr_perception.evaluation import evaluate_baseline_tracking
from amr_perception.training import train_custom_model
from amr_perception.utils import setup_logging

logger = logging.getLogger(__name__)


def track_cli(args: Optional[List[str]] = None) -> int:
    """CLI entry point for tracking."""
    parser = argparse.ArgumentParser(
        description="Run baseline object tracking with YOLO + ByteTrack",
        prog="amr-track",
    )
    parser.add_argument("video", help="Path to input video file")
    parser.add_argument("--model", default="yolo26s.pt", help="YOLO model name or path")
    parser.add_argument("--tracker", default="configs/bytetrack.yaml", help="ByteTrack config path")
    parser.add_argument("--output-dir", default="results/baseline", help="Output directory")
    parser.add_argument("--model-dir", default="models/checkpoints", help="Model directory")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold")
    parser.add_argument("--iou", type=float, default=0.7, help="IoU threshold for NMS")
    parser.add_argument("--save-video", action="store_true", help="Save annotated video")
    parser.add_argument("--log-level", default="INFO", help="Logging level")

    parsed = parser.parse_args(args)
    setup_logging(log_level=parsed.log_level)

    try:
        run_tracking_baseline(
            video_path=parsed.video,
            model_name=parsed.model,
            tracker_config=parsed.tracker,
            output_dir=parsed.output_dir,
            model_dir=parsed.model_dir,
            conf_threshold=parsed.conf,
            iou_threshold=parsed.iou,
            save_video=parsed.save_video,
        )
        return 0
    except Exception as exc:
        logger.error("Tracking failed: %s", exc, exc_info=True)
        return 1


def eval_cli(args: Optional[List[str]] = None) -> int:
    """CLI entry point for evaluation."""
    parser = argparse.ArgumentParser(
        description="Evaluate tracking performance using MOT metrics",
        prog="amr-eval",
    )
    parser.add_argument("video", help="Path to input video file")
    parser.add_argument("--gt", default=None, help="Path to ground truth annotations")
    parser.add_argument("--model", default="yolo26s.pt", help="YOLO model name or path")
    parser.add_argument("--model-dir", default="models/checkpoints", help="Model directory")
    parser.add_argument("--tracker", default="configs/bytetrack.yaml", help="ByteTrack config path")
    parser.add_argument("--output-dir", default="results/evaluation", help="Output directory")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold")
    parser.add_argument("--iou", type=float, default=0.7, help="IoU threshold")
    parser.add_argument("--frames", type=int, default=500, help="Max frames to process")
    parser.add_argument("--log-level", default="INFO", help="Logging level")

    parsed = parser.parse_args(args)
    setup_logging(log_level=parsed.log_level)

    try:
        evaluate_baseline_tracking(
            video_path=parsed.video,
            ground_truth_file=parsed.gt,
            model_name=parsed.model,
            model_path=parsed.model_dir,
            tracker_config=parsed.tracker,
            output_dir=parsed.output_dir,
            conf_threshold=parsed.conf,
            iou_threshold=parsed.iou,
            frame_limit=parsed.frames,
        )
        return 0
    except Exception as exc:
        logger.error("Evaluation failed: %s", exc, exc_info=True)
        return 1


def train_cli(args: Optional[List[str]] = None) -> int:
    """CLI entry point for training."""
    parser = argparse.ArgumentParser(
        description="Fine-tune YOLO on custom dataset",
        prog="amr-train",
    )
    parser.add_argument("data", help="Path to data.yaml")
    parser.add_argument("--model", default="yolo26s.pt", help="Base model name or path")
    parser.add_argument("--epochs", type=int, default=30, help="Number of epochs")
    parser.add_argument("--batch", type=int, default=16, help="Batch size")
    parser.add_argument("--imgsz", type=int, default=640, help="Input image size")
    parser.add_argument("--device", type=int, default=0, help="GPU device ID")
    parser.add_argument("--checkpoint-dir", default="models/checkpoints", help="Checkpoint directory")
    parser.add_argument("--experiment", default="amr_perception", help="MLflow experiment name")
    parser.add_argument("--log-level", default="INFO", help="Logging level")

    parsed = parser.parse_args(args)
    setup_logging(log_level=parsed.log_level)

    try:
        train_custom_model(
            data_yaml=parsed.data,
            model_name=parsed.model,
            epochs=parsed.epochs,
            batch_size=parsed.batch,
            img_size=parsed.imgsz,
            device=parsed.device,
            checkpoint_dir=parsed.checkpoint_dir,
            experiment_name=parsed.experiment,
        )
        return 0
    except Exception as exc:
        logger.error("Training failed: %s", exc, exc_info=True)
        return 1


def main(argv: Optional[List[str]] = None) -> int:
    if len(sys.argv) > 1:
        tool = sys.argv[1]
        if tool == "track":
            return track_cli(sys.argv[2:])
        if tool == "eval":
            return eval_cli(sys.argv[2:])
        if tool == "train":
            return train_cli(sys.argv[2:])

    print(
        "Usage: amr-perception <tool> [args]\n\n"
        "Tools:\n"
        "  track  - Run object tracking on video\n"
        "  eval   - Evaluate tracking performance\n"
        "  train  - Fine-tune YOLO model\n"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
