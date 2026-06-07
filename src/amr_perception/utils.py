"""
Utility functions for AMR Perception pipeline.

This module provides shared infrastructure for logging, video I/O,
path management, and frame reading.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import cv2
import numpy as np


def setup_logging(log_level: str = "INFO") -> None:
    """Configure logging for the AMR Perception pipeline.

    Args:
        log_level: Python log level name (e.g. INFO, DEBUG).
    """
    logging.basicConfig(
        level=getattr(logging, log_level.upper(), logging.INFO),
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def check_video_file(video_path: str) -> Tuple[bool, str]:
    """Validate that a video file exists and is readable.

    Args:
        video_path: Filesystem path to the video.

    Returns:
        Tuple of ``(is_valid, error_message)`` where ``error_message``
        is empty when valid.
    """
    path = Path(video_path)

    if not path.exists():
        return False, f"Video file not found: {video_path}"

    if not path.suffix.lower() in {".mp4", ".avi", ".mov", ".mkv"}:
        return False, f"Unsupported video format: {path.suffix}"

    return True, ""


def get_video_info(video_path: str) -> Dict[str, Any]:
    """Extract video metadata using OpenCV.

    Args:
        video_path: Filesystem path to the video.

    Returns:
        Dictionary containing frame count, fps, resolution, and duration.

    Raises:
        ValueError: If the video cannot be opened.
    """
    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {video_path}")

    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    duration_sec = frame_count / fps if fps > 0 else 0.0

    cap.release()

    return {
        "frame_count": frame_count,
        "fps": fps,
        "width": width,
        "height": height,
        "duration_sec": duration_sec,
    }


def ensure_dir(path: str) -> Path:
    """Create a directory if it does not already exist.

    Args:
        path: Directory path to create.

    Returns:
        The created (or existing) Path.
    """
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


class FrameReader:
    """Context manager for reading video frames sequentially.

    Example:
        with FrameReader("video.mp4") as reader:
            for idx, frame in reader:
                process(frame)
    """

    def __init__(self, video_path: str) -> None:
        self.video_path = video_path
        self.cap: Optional[cv2.VideoCapture] = None

    def __enter__(self) -> FrameReader:
        self.cap = cv2.VideoCapture(self.video_path)
        if not self.cap.isOpened():
            raise ValueError(f"Cannot open video: {self.video_path}")
        return self

    def __exit__(self, *args: Any) -> None:
        if self.cap is not None:
            self.cap.release()

    def __iter__(self):
        self.frame_idx = 0
        while self.cap is not None:
            ret, frame = self.cap.read()
            if not ret:
                break
            yield self.frame_idx, frame
            self.frame_idx += 1
