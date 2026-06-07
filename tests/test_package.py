"""
Tests for AMR Perception package.

This test suite focuses on utility functions, evaluator behavior,
and pipeline orchestration with minimal external dependencies.
"""

from __future__ import annotations

import logging
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

import cv2
import numpy as np
import pandas as pd
import pytest

from amr_perception.tracking import TrackingPipeline, run_tracking_baseline
from amr_perception.training import _TRAIN_CONFIG, train_custom_model, export_model
from amr_perception.evaluation import TrackingEvaluator, evaluate_baseline_tracking
from amr_perception.utils import (
    FrameReader,
    check_video_file,
    ensure_dir,
    get_video_info,
    setup_logging,
)


@pytest.fixture(autouse=True)
def _configure_logging() -> None:
    setup_logging("WARNING")
    logging.getLogger("amr_perception").setLevel(logging.WARNING)
    logging.getLogger("ultralytics").setLevel(logging.CRITICAL)


@pytest.fixture()
def temp_dir(tmp_path: Path) -> Path:
    return tmp_path


class TestCheckVideoFile:
    def test_missing_file_returns_false(self) -> None:
        ok, msg = check_video_file("missing_video.mp4")
        assert ok is False
        assert "not found" in msg.lower()

    def test_unsupported_extension(self, temp_dir: Path) -> None:
        p = temp_dir / "video.txt"
        p.write_text("data")
        ok, msg = check_video_file(str(p))
        assert ok is False
        assert "unsupported" in msg.lower()

    def test_supported_extension_is_valid(self, temp_dir: Path) -> None:
        p = temp_dir / "video.mp4"
        p.write_bytes(b"\x00" * 16)
        ok, msg = check_video_file(str(p))
        assert ok is True
        assert msg == ""


class TestEnsureDir:
    def test_creates_new_directory(self, temp_dir: Path) -> None:
        target = temp_dir / "a" / "b" / "c"
        result = ensure_dir(str(target))
        assert result.exists()
        assert result.is_dir()

    def test_existing_directory_is_idempotent(self, temp_dir: Path) -> None:
        assert ensure_dir(str(temp_dir)).exists()


class TestGetVideoInfo:
    def test_returns_expected_keys(self, temp_dir: Path) -> None:
        path = _write_dummy_video(temp_dir / "dummy.mp4")
        info = get_video_info(str(path))
        assert "frame_count" in info
        assert "fps" in info
        assert "width" in info
        assert "height" in info
        assert "duration_sec" in info

    def test_raises_on_invalid_path(self) -> None:
        with pytest.raises(ValueError):
            get_video_info("does_not_exist.mp4")


class TestFrameReader:
    def test_reads_frames(self, temp_dir: Path) -> None:
        path = _write_dummy_video(temp_dir / "dummy.mp4")
        with FrameReader(str(path)) as reader:
            frames = list(reader)
        assert len(frames) == 2
        assert all(idx in (0, 1) for idx, _ in frames)

    def test_releases_capture_on_exit(self, temp_dir: Path) -> None:
        path = _write_dummy_video(temp_dir / "dummy.mp4")
        reader = FrameReader(str(path))
        with reader:
            pass
        assert reader.cap is not None
        assert reader.cap.isOpened() is False


class TestTrackingEvaluator:
    def test_empty_data_returns_empty_metrics(self) -> None:
        evaluator = TrackingEvaluator(output_dir="results/evaluation")
        assert evaluator.evaluate() == {}

    def test_evaluate_requires_both_sides(self) -> None:
        evaluator = TrackingEvaluator(output_dir="results/evaluation")
        evaluator.add_prediction(0, 1, (0.0, 0.0, 1.0, 1.0), conf=0.9)
        assert evaluator.evaluate() == {}

    def test_save_results_creates_csv(self, temp_dir: Path) -> None:
        evaluator = TrackingEvaluator(output_dir=str(temp_dir))
        results = {"mota": 0.42, "idf1": 0.88}
        out = evaluator.save_results(results, filename="metrics.csv")
        assert out.exists()
        df = pd.read_csv(str(out))
        assert "mota" in df.columns
        assert "idf1" in df.columns


class TestTrackingPipeline:
    def test_init_stores_defaults(self, temp_dir: Path) -> None:
        pipeline = TrackingPipeline()
        assert pipeline.model_name == "yolo26s.pt"
        assert pipeline.tracker_config == "configs/bytetrack.yaml"
        assert pipeline.classes_of_interest is not None

    def test_run_raises_on_missing_video(self, temp_dir: Path) -> None:
        pipeline = TrackingPipeline()
        with pytest.raises(ValueError):
            pipeline.run(str(temp_dir / "missing.mp4"))


def _write_dummy_video(path: Path, frame_count: int = 2) -> Path:
    """Create a minimal valid-ish MP4 container using OpenCV."""
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(
        str(path),
        fourcc,
        10.0,
        (64, 48),
    )
    for _ in range(frame_count):
        writer.write(np.zeros((48, 64, 3), dtype=np.uint8))
    writer.release()
    return path


class TestTrainConfig:
    def test_train_config_is_nonempty(self) -> None:
        assert len(_TRAIN_CONFIG) > 0

    def test_train_config_defaults(self) -> None:
        assert _TRAIN_CONFIG["optimizer"] == "SGD"
        assert _TRAIN_CONFIG["augment"] is True
