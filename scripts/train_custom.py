"""
Backward-compatible wrapper for the training pipeline.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

from amr_perception.training import train_custom_model, export_model
from amr_perception.utils import setup_logging

setup_logging(log_level="INFO")
logger = logging.getLogger(__name__)


def main() -> int:
    data_yaml = Path("../datasets/combined_traffic_warehouse/data.yaml")

    train_results = train_custom_model(
        data_yaml=str(data_yaml),
        model_name="yolo26s.pt",
        epochs=30,
        batch_size=16,
        img_size=640,
        device=0,
        checkpoint_dir="models/checkpoints",
    )

    if train_results.get("best_model_path"):
        export_model(
            model_path=train_results["best_model_path"],
            export_format="engine",
            output_dir="models/exported",
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
