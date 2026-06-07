"""
Tracking module for AMR Perception.

Provides tracking pipeline and baseline inference logic using
YOLO and ByteTrack.
"""

from __future__ import annotations

import logging
import os
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Optional

from ultralytics import YOLO
import supervision as sv

from amr_perception.utils import ensure_dir, get_video_info, check_video_file, setup_logging

os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")

try:
    import mlflow  # noqa: WPS433
except Exception:  # pragma: no cover
    mlflow = None  # type: ignore[assignment]

import mlflow.pytorch  # type: ignore[no-redef]  # noqa: E402

setup_logging(log_level="INFO")
logger = logging.getLogger(__name__)

CLASSES_OF_INTEREST = {
    0: "person",
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck",
}


class TrackingPipeline:
    """End-to-end tracking pipeline for a single video.

    Handles model loading, frame-by-frame tracking, metric collection,
    and optional result persistence.
    """

    def __init__(
        self,
        model_name: str = "yolo26s.pt",
        model_dir: str = "models/checkpoints",
        tracker_config: str = "configs/bytetrack.yaml",
        classes_of_interest: Optional[Dict[int, str]] = None,
    ) -> None:
        self.model_name = model_name
        self.model_dir = Path(model_dir)
        self.tracker_config = tracker_config
        self.classes_of_interest = classes_of_interest or CLASSES_OF_INTEREST
        self.metrics: Dict[str, Any] = {}

    def run(
        self,
        video_path: str,
        output_dir: str = "results/baseline",
        conf_threshold: float = 0.25,
        iou_threshold: float = 0.7,
        save_video: bool = False,
        frame_limit: Optional[int] = None,
        experiment_name: str = "amr_perception",
        run_name: str = "baseline_yolo26s_street",
    ) -> Dict[str, Any]:
        """Execute tracking on the provided video.

        Args:
            video_path: Input video path.
            output_dir: Directory to write results into.
            conf_threshold: Detection confidence threshold.
            iou_threshold: IoU threshold for NMS.
            save_video: Whether to write annotated output video.
            frame_limit: Optional maximum frames to process.
            experiment_name: MLflow experiment name.
            run_name: MLflow run name.

        Returns:
            Aggregated tracking metrics.

        Raises:
            ValueError: If the video cannot be read.
        """
        ok, err = check_video_file(video_path)
        if not ok:
            raise ValueError(err)

        output_path = ensure_dir(output_dir)
        model_path = ensure_dir(self.model_dir)

        if mlflow:
            mlflow.set_tracking_uri(
                f"file:///{(Path(__file__).parent.parent.parent / 'mlruns').as_posix()}"
            )
            mlflow.set_experiment(experiment_name)

        logger.info("Starting tracking: video=%s model=%s", video_path, self.model_name)
        video_info = get_video_info(video_path)

        writer = None
        if save_video:
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(
                str(output_path / "tracked_baseline.mp4"),
                fourcc,
                int(video_info["fps"]),
                (video_info["width"], video_info["height"]),
            )
        else:
            writer = None

        metrics = self._init_metrics(video_info)

        try:
            with mlflow.start_run(run_name=run_name) if mlflow else _nullcontext():
                model = self._load_model(model_path)
                self._log_params(mlflow, video_info, conf_threshold, iou_threshold)

                for frame_idx, frame in self._frame_generator(video_path, frame_limit):
                    start_time = time.time()
                    results = model.track(
                        frame,
                        persist=True,
                        tracker=self.tracker_config,
                        conf=conf_threshold,
                        iou=iou_threshold,
                        classes=list(self.classes_of_interest.keys()),
                        verbose=False,
                    )
                    inference_time = time.time() - start_time

                    result = results[0]
                    annotated_frame = result.plot()

                    if writer is not None:
                        writer.write(annotated_frame)

                    self._update_metrics(metrics, result, inference_time)

                    if (frame_idx + 1) % 30 == 0:
                        self._log_progress(logger, frame_idx, metrics, video_info)

            self._finalize_metrics(metrics)
            self._log_metrics_to_mlflow(mlflow, metrics)

            logger.info("Tracking complete | frames=%d avg_fps=%.2f",
                        metrics["total_frames"], metrics.get("avg_fps", 0))

            if save_video and writer is not None:
                logger.info("Annotated video saved to %s", output_path / "tracked_baseline.mp4")

            return metrics
        finally:
            if writer is not None:
                writer.release()

    @staticmethod
    def _load_model(model_path: Path) -> YOLO:
        logger.info("Loading model from %s", model_path)
        return YOLO(str(model_path / "yolo26s.pt"))

    @staticmethod
    def _init_metrics(video_info: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "total_frames": 0,
            "fps_list": [],
            "detections_per_frame": [],
            "tracks_per_frame": [],
            "class_counts": defaultdict(int),
            "unique_track_ids": set(),
            "video_info": video_info,
        }

    @staticmethod
    def _frame_generator(video_path: str, frame_limit: Optional[int]):
        import cv2  # type: ignore[import]

        cap = cv2.VideoCapture(video_path)
        frame_idx = 0
        try:
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break
                yield frame_idx, frame
                frame_idx += 1
                if frame_limit is not None and frame_idx >= frame_limit:
                    break
        finally:
            cap.release()

    @staticmethod
    def _update_metrics(metrics: Dict[str, Any], result: Any, inference_time: float) -> None:
        metrics["total_frames"] += 1
        fps = 1.0 / inference_time if inference_time > 0 else 0.0
        metrics["fps_list"].append(fps)

        if result.boxes is not None and len(result.boxes) > 0:
            metrics["detections_per_frame"].append(len(result.boxes))
            if result.boxes.cls is not None:
                for cls_id in result.boxes.cls:
                    cls_name = CLASSES_OF_INTEREST.get(int(cls_id), "unknown")
                    metrics["class_counts"][cls_name] += 1

        if getattr(result.boxes, "id", None) is not None:
            track_ids = {int(tid) for tid in result.boxes.id}
            metrics["unique_track_ids"].update(track_ids)
            metrics["tracks_per_frame"].append(len(track_ids))

    @staticmethod
    def _finalize_metrics(metrics: Dict[str, Any]) -> None:
        if metrics["fps_list"]:
            metrics["avg_fps"] = sum(metrics["fps_list"]) / len(metrics["fps_list"])
            metrics["max_fps"] = max(metrics["fps_list"])
            metrics["min_fps"] = min(metrics["fps_list"])
        if metrics["detections_per_frame"]:
            metrics["avg_detections"] = sum(metrics["detections_per_frame"]) / len(
                metrics["detections_per_frame"]
            )
            metrics["max_detections"] = max(metrics["detections_per_frame"])
        if metrics["tracks_per_frame"]:
            metrics["avg_tracks"] = sum(metrics["tracks_per_frame"]) / len(
                metrics["tracks_per_frame"]
            )
            metrics["max_tracks"] = max(metrics["tracks_per_frame"])
        metrics["unique_track_count"] = len(metrics["unique_track_ids"])

    @staticmethod
    def _log_params(mlflow_module: Any, video_info: Dict[str, Any],
                    conf_threshold: float, iou_threshold: float) -> None:
        if not mlflow_module:
            return
        mlflow_module.log_param("tracker", "bytetrack")
        mlflow_module.log_param("conf_threshold", conf_threshold)
        mlflow_module.log_param("iou_threshold", iou_threshold)
        mlflow_module.log_param("video_fps", video_info["fps"])
        mlflow_module.log_param("video_resolution", f"{video_info['width']}x{video_info['height']}")

    @staticmethod
    def _log_metrics_to_mlflow(mlflow_module: Any, metrics: Dict[str, Any]) -> None:
        if not mlflow_module:
            return
        mlflow_module.log_param("model", "yolo26s.pt")
        mlflow_module.log_metric("avg_fps", metrics.get("avg_fps", 0))
        mlflow_module.log_metric("max_fps", metrics.get("max_fps", 0))
        mlflow_module.log_metric("min_fps", metrics.get("min_fps", 0))
        mlflow_module.log_metric("total_frames", metrics["total_frames"])
        mlflow_module.log_metric("avg_detections_per_frame", metrics.get("avg_detections", 0))
        mlflow_module.log_metric("unique_track_count", metrics["unique_track_count"])
        mlflow_module.log_metric("avg_tracks", metrics.get("avg_tracks", 0))
        for cls_name, count in metrics["class_counts"].items():
            mlflow_module.log_metric(f"class_{cls_name}_count", count)

    @staticmethod
    def _log_progress(logger_: logging.Logger, frame_idx: int,
                      metrics: Dict[str, Any], video_info: Dict[str, Any]) -> None:
        avg_fps = (
            sum(metrics["fps_list"][-30:]) / 30
            if len(metrics["fps_list"]) >= 30
            else metrics["fps_list"][-1]
        )
        last_dets = metrics["detections_per_frame"][-1] if metrics["detections_per_frame"] else 0
        logger_.info(
            "Frame %d/%d | FPS: %.1f | detections=%d",
            frame_idx + 1,
            video_info["frame_count"],
            avg_fps,
            last_dets,
        )


def run_tracking_baseline(
    video_path: str,
    model_name: str = "yolo26s.pt",
    tracker_config: str = "configs/bytetrack.yaml",
    output_dir: str = "results/baseline",
    model_dir: str = "models/checkpoints",
    conf_threshold: float = 0.25,
    iou_threshold: float = 0.7,
    save_video: bool = False,
) -> Dict[str, Any]:
    """Convenience wrapper to run baseline tracking on a video.

    Args:
        video_path: Path to the input video.
        model_name: YOLO model identifier or filename.
        tracker_config: Path to the ByteTrack YAML config.
        output_dir: Destination directory for results.
        model_dir: Directory for storing/loading models.
        conf_threshold: Minimum detection confidence.
        iou_threshold: IoU threshold for NMS.
        save_video: Persist annotated video.

    Returns:
        Dictionary with collected tracking metrics.
    """
    pipeline = TrackingPipeline(
        model_name=model_name,
        model_dir=model_dir,
        tracker_config=tracker_config,
    )
    return pipeline.run(
        video_path=video_path,
        output_dir=output_dir,
        conf_threshold=conf_threshold,
        iou_threshold=iou_threshold,
        save_video=save_video,
    )
