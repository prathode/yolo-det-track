"""
AMR Perception - Real-time multi-object detection and tracking for Autonomous Mobile Robots.
"""

from amr_perception.utils import (
    check_video_file,
    ensure_dir,
    FrameReader,
    get_video_info,
    setup_logging,
)
from amr_perception.tracking import TrackingPipeline, run_tracking_baseline
from amr_perception.evaluation import TrackingEvaluator, evaluate_baseline_tracking
from amr_perception.training import train_custom_model, export_model

__version__ = "0.1.0"

__all__ = [
    "setup_logging",
    "check_video_file",
    "get_video_info",
    "FrameReader",
    "ensure_dir",
    "TrackingPipeline",
    "run_tracking_baseline",
    "TrackingEvaluator",
    "evaluate_baseline_tracking",
    "train_custom_model",
    "export_model",
]
