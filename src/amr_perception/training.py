"""
Training module for AMR Perception.

Provides fine-tuning and model export utilities using Ultralytics YOLO.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, Optional

from ultralytics import YOLO

from amr_perception.utils import ensure_dir, setup_logging

setup_logging(log_level="INFO")
logger = logging.getLogger(__name__)

_TRAIN_CONFIG: Dict[str, Any] = {
    "augment": True,
    "mosaic": True,
    "flipud": 0.5,
    "fliplr": 0.5,
    "degrees": 10.0,
    "translate": 0.1,
    "scale": 0.5,
    "hsv_h": 0.015,
    "hsv_s": 0.7,
    "hsv_v": 0.4,
    "save": True,
    "cache": True,
    "optimizer": "SGD",
    "lr0": 0.01,
    "lrf": 0.01,
    "momentum": 0.937,
    "weight_decay": 0.0005,
}


def train_custom_model(
    data_yaml: str,
    model_name: str = "yolo26s.pt",
    epochs: int = 30,
    batch_size: int = 16,
    img_size: int = 640,
    patience: int = 15,
    device: int = 0,
    checkpoint_dir: str = "models/checkpoints",
    experiment_name: str = "amr_perception",
    run_name: Optional[str] = None,
    project: str = "runs/train",
    log_to_mlflow: bool = True,
) -> Dict[str, Any]:
    """Fine-tune YOLO on a custom dataset.

    Args:
        data_yaml: Path to the dataset YAML configuration.
        model_name: Pretrained YOLO model name or path.
        epochs: Number of training epochs.
        batch_size: Batch size per GPU/worker.
        img_size: Input resolution.
        patience: Early-stopping patience (epochs).
        device: CUDA device index.
        checkpoint_dir: Directory to persist artifacts.
        experiment_name: MLflow experiment name.
        run_name: Optional MLflow run name.
        project: Ultralytics project directory.
        log_to_mlflow: Whether to log parameters and artifacts.

    Returns:
        Dictionary summarizing training outputs.

    Raises:
        FileNotFoundError: If ``data_yaml`` does not exist.
    """
    data_path = Path(data_yaml)
    if not data_path.exists():
        raise FileNotFoundError(f"Dataset YAML not found: {data_yaml}")

    checkpoint_path = ensure_dir(checkpoint_dir)

    if log_to_mlflow:
        try:
            import mlflow

            script_dir = Path(__file__).parent.resolve()
            mlflow.set_tracking_uri(
                f"file:///{(script_dir.parent.parent / 'mlruns').as_posix()}"
            )
            mlflow.set_experiment(experiment_name)
        except Exception as exc:  # pragma: no cover
            logger.warning("MLflow configuration failed: %s", exc)

    if run_name is None:
        run_name = f"finetune_yolo26s_ep{epochs}"

    logger.info("Starting fine-tuning: run=%s epochs=%d batch=%d", run_name, epochs, batch_size)

    model = YOLO(model_name)
    train_cfg = {
        "data": str(data_path),
        "epochs": epochs,
        "imgsz": img_size,
        "batch": batch_size,
        "device": device,
        "patience": patience,
        "project": project,
        "name": run_name,
        "exist_ok": False,
        "verbose": True,
        **_TRAIN_CONFIG,
    }

    if log_to_mlflow:
        try:
            import mlflow

            with mlflow.start_run(run_name=run_name):
                for k, v in train_cfg.items():
                    mlflow.log_param(k, v)
                _train(model, train_cfg, checkpoint_path, log_to_mlflow=True)
        except Exception as exc:
            logger.warning("MLflow logging failed: %s", exc)
            _train(model, train_cfg, checkpoint_path, log_to_mlflow=False)
    else:
        _train(model, train_cfg, checkpoint_path, log_to_mlflow=False)

    best_path = Path(project) / run_name / "weights" / "best.pt"
    return {
        "best_model_path": str(best_path) if best_path.exists() else None,
        "checkpoint_dir": str(checkpoint_path),
        "run_name": run_name,
    }


def _train(
    model: YOLO, cfg: Dict[str, Any], checkpoint_path: Path, log_to_mlflow: bool = False
) -> Any:
    results = model.train(**cfg)

    if log_to_mlflow:
        try:
            import mlflow

            if hasattr(results, "results_dict"):
                results_dict = results.results_dict  # type: ignore[attr-defined]
                metric_map = {
                    "metrics/mAP50": "final_mAP50",
                    "metrics/mAP50-95": "final_mAP50_95",
                    "val/box_loss": "final_val_box_loss",
                }
                for src, dst in metric_map.items():
                    if src in results_dict:
                        mlflow.log_metric(dst, results_dict[src])

            best_model_path = checkpoint_path / "finetuned_model" / "weights" / "best.pt"
            if best_model_path.exists():
                mlflow.log_artifact(str(best_model_path))
                try:
                    mlflow.pytorch.log_model(
                        model.model,
                        artifact_path="pytorch_model",
                        extra_files=[str(best_model_path)],
                    )
                except Exception as exc:
                    logger.warning("Could not log PyTorch model artifact: %s", exc)
        except Exception as exc:
            logger.warning("MLflow result logging failed: %s", exc)

    return results


def export_model(
    model_path: str,
    export_format: str = "engine",
    output_dir: str = "models/exported",
    half: bool = True,
    device: Optional[int] = 0,
    imgsz: int = 640,
) -> Optional[Path]:
    """Export a trained YOLO model to an optimized runtime format.

    Args:
        model_path: Path to the ``.pt`` checkpoint.
        export_format: Target format (``engine``, ``onnx``, etc.).
        output_dir: Output directory for artifacts.
        half: Use FP16 precision if supported.
        device: Target GPU index.
        imgsz: Inference image size.

    Returns:
        Path to the exported model, or ``None`` on failure.
    """
    out = ensure_dir(output_dir)
    logger.info("Exporting model to %s format", export_format)

    try:
        model = YOLO(model_path)
        export_path = model.export(
            format=export_format,
            half=half,
            device=device,
            imgsz=imgsz,
        )
        logger.info("Model exported to %s", export_path)
        return Path(export_path)
    except Exception as exc:
        logger.error("Export failed: %s", exc)
        return None
