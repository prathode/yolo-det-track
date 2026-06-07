"""
Evaluation module for AMR Perception.

Provides MOT metrics computation and baseline evaluation using
py-motmetrics and MLflow.
"""

from __future__ import annotations

import logging
import os
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")

import numpy as np
import pandas as pd

from amr_perception.utils import ensure_dir, get_video_info, check_video_file, setup_logging

try:
    import mlflow  # noqa: WPS433
except Exception:  # pragma: no cover
    mlflow = None  # type: ignore[assignment]

try:
    import motmetrics as mm  # type: ignore[import]
except Exception:  # pragma: no cover
    mm = None  # type: ignore[assignment]

from ultralytics import YOLO

setup_logging(log_level="INFO")
logger = logging.getLogger(__name__)


class TrackingEvaluator:
    """Collects ground truth and predictions for MOT evaluation."""

    def __init__(self, output_dir: str = "results/evaluation") -> None:
        self.output_dir = ensure_dir(output_dir)
        self.ground_truth: Dict[int, Dict[int, Tuple[float, float, float, float]]] = defaultdict(dict)
        self.predictions: Dict[int, Dict[int, Tuple[Tuple[float, float, float, float], float]]] = defaultdict(dict)

    def add_ground_truth(
        self,
        frame_id: int,
        track_id: int,
        bbox: Tuple[float, float, float, float],
    ) -> None:
        """Record a ground-truth detection."""
        self.ground_truth[frame_id][track_id] = bbox

    def add_prediction(
        self,
        frame_id: int,
        track_id: int,
        bbox: Tuple[float, float, float, float],
        confidence: float = 1.0,
    ) -> None:
        """Record a predicted detection."""
        self.predictions[frame_id][track_id] = (bbox, confidence)

    def evaluate(self) -> Dict[str, float]:
        """Compute MOT metrics over accumulated data."""
        if not self.ground_truth or not self.predictions:
            logger.warning("No ground truth or predictions available to evaluate.")
            return {}

        gt_data, pred_data = self._build_metric_frames()
        gt_df = pd.DataFrame(gt_data, columns=["FrameId", "Id", "X", "Y", "Width", "Height", "Conf", "ClassId", "Visibility"])
        pred_df = pd.DataFrame(pred_data, columns=["FrameId", "Id", "X", "Y", "Width", "Height", "Conf", "ClassId", "Visibility"])

        accumulator = mm.MOTAccumulator(auto_id=True)
        for frame_id in sorted(set(gt_df["FrameId"]) | set(pred_df["FrameId"])):
            gt_mask = gt_df["FrameId"] == frame_id
            pred_mask = pred_df["FrameId"] == frame_id

            gt_boxes = gt_df.loc[gt_mask, ["X", "Y", "Width", "Height"]].values
            pred_boxes = pred_df.loc[pred_mask, ["X", "Y", "Width", "Height"]].values
            gt_ids = gt_df.loc[gt_mask, "Id"].values
            pred_ids = pred_df.loc[pred_mask, "Id"].values

            if len(gt_boxes) == 0 and len(pred_boxes) == 0:
                continue

            distances = mm.distances.iou_matrix(gt_boxes, pred_boxes, max_iou=0.5)
            accumulator.update(gt_ids, pred_ids, distances)

        metrics = mm.metrics.create()
        summary = metrics.compute(
            accumulator,
            metrics=[
                "num_frames",
                "mota",
                "motp",
                "precision",
                "recall",
                "idp",
                "idr",
                "idf1",
                "num_switches",
            ],
            name="AMR_Tracking",
        )
        return summary.to_dict()["AMR_Tracking"]

    def save_results(self, results: Dict[str, float], filename: str = "mot_metrics.csv") -> Path:
        """Persist evaluation results to CSV."""
        out = self.output_dir / filename
        pd.DataFrame([results]).to_csv(out, index=False)
        logger.info("Metrics saved to %s", out)
        return out

    def _build_metric_frames(self) -> Tuple[List[list], List[list]]:
        gt_data: List[list] = []
        pred_data: List[list] = []

        all_frames = sorted(
            set(self.ground_truth.keys()) | set(self.predictions.keys())
        )

        for frame_id in all_frames:
            if frame_id in self.ground_truth:
                for track_id, bbox in self.ground_truth[frame_id].items():
                    x_min, y_min, x_max, y_max = bbox
                    w, h = x_max - x_min, y_max - y_min
                    gt_data.append([frame_id, track_id, x_min, y_min, w, h, 1.0, 0, 1])

            if frame_id in self.predictions:
                for track_id, (bbox, conf) in self.predictions[frame_id].items():
                    x_min, y_min, x_max, y_max = bbox
                    w, h = x_max - x_min, y_max - y_min
                    pred_data.append([frame_id, track_id, x_min, y_min, w, h, conf, 0, 1])

        return gt_data, pred_data


def evaluate_baseline_tracking(
    video_path: str,
    ground_truth_file: Optional[str] = None,
    model_name: str = "yolo26s.pt",
    model_path: str = "models/checkpoints",
    tracker_config: str = "configs/bytetrack.yaml",
    output_dir: str = "results/evaluation",
    conf_threshold: float = 0.25,
    iou_threshold: float = 0.7,
    frame_limit: int = 500,
) -> Dict[str, Any]:
    """Run tracking inference and compute MOT metrics if ground truth is available."""
    is_valid, err = check_video_file(video_path)
    if not is_valid:
        raise ValueError(err)

    output_path = ensure_dir(output_dir)

    if mlflow:
        try:
            script_dir = Path(__file__).parent.resolve()
            mlflow.set_tracking_uri(
                f"file:///{(script_dir.parent.parent / 'mlruns').as_posix()}"
            )
            mlflow.set_experiment("amr_perception")
        except Exception as exc:  # pragma: no cover
            logger.warning("MLflow configuration failed: %s", exc)

    model = YOLO(f"{model_path}/{model_name}")
    video_info = get_video_info(video_path)
    evaluator = TrackingEvaluator(output_dir=str(output_path))

    inference_times: List[float] = []
    class_counts: Dict[str, int] = defaultdict(int)
    frame_idx = 0

    logger.info("Evaluating tracking on: %s", video_path)

    import cv2

    cap = cv2.VideoCapture(video_path)
    try:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            start = time.time()
            results = model.track(
                frame,
                persist=True,
                tracker=tracker_config,
                conf=conf_threshold,
                iou=iou_threshold,
                verbose=False,
            )
            inference_times.append(time.time() - start)

            result = results[0]
            if result.boxes is not None and len(result.boxes) > 0:
                box_obj = result.boxes
                for idx in range(len(box_obj)):
                    track_id = int(box_obj.id[idx]) if box_obj.id is not None else -1
                    bbox = box_obj.xyxy[idx].tolist()
                    conf = float(box_obj.conf[idx])
                    evaluator.add_prediction(frame_idx, track_id, bbox, conf)

                    if box_obj.cls is not None:
                        class_counts[f"class_{int(box_obj.cls[idx])}"] += 1

            if (frame_idx + 1) % 100 == 0:
                logger.info("Processed %d frames...", frame_idx + 1)

            frame_idx += 1
            if frame_idx >= frame_limit:
                logger.info("Evaluation limited to %d frames", frame_limit)
                break
    finally:
        cap.release()

    mot_metrics = evaluator.evaluate() if ground_truth_file else {}
    avg_itime = float(np.mean(inference_times)) if inference_times else 0.0
    perf_metrics: Dict[str, Any] = {
        "total_frames": frame_idx,
        "avg_inference_time_ms": avg_itime * 1000,
        "avg_fps": 1.0 / avg_itime if avg_itime > 0 else 0.0,
    }

    all_metrics: Dict[str, Any] = {**mot_metrics, **perf_metrics, **class_counts}
    evaluator.save_results(all_metrics, "evaluation_results.csv")

    if mlflow:
        try:
            with mlflow.start_run(run_name="evaluation_baseline"):
                mlflow.log_metrics(
                    {k: v for k, v in all_metrics.items() if isinstance(v, (int, float))}
                )
        except Exception as exc:
            logger.warning("MLflow logging failed: %s", exc)

    logger.info("Evaluation complete | frames=%d avg_fps=%.2f", frame_idx, perf_metrics["avg_fps"])

    if mot_metrics:
        logger.info(
            "MOTA=%.2f%% IDF1=%.2f%% Precision=%.2f%% Recall=%.2f%%",
            mot_metrics.get("mota", 0) * 100,
            mot_metrics.get("idf1", 0) * 100,
            mot_metrics.get("precision", 0) * 100,
            mot_metrics.get("recall", 0) * 100,
        )

    return all_metrics
