"""
Utility functions for AMR perception pipeline
"""
import cv2
import numpy as np
from pathlib import Path
from typing import Tuple, Dict, Any
import logging

logger = logging.getLogger(__name__)


def setup_logging(log_level: str = "INFO") -> None:
    """Configure logging for the pipeline"""
    logging.basicConfig(
        level=log_level,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )


def check_video_file(video_path: str) -> Tuple[bool, str]:
    """
    Validate video file exists and is readable
    
    Args:
        video_path: Path to video file
        
    Returns:
        Tuple of (is_valid, error_message)
    """
    path = Path(video_path)
    
    if not path.exists():
        return False, f"Video file not found: {video_path}"
    
    if not path.suffix.lower() in ['.mp4', '.avi', '.mov', '.mkv']:
        return False, f"Unsupported video format: {path.suffix}"
    
    return True, ""


def get_video_info(video_path: str) -> Dict[str, Any]:
    """
    Extract video properties using OpenCV
    
    Args:
        video_path: Path to video file
        
    Returns:
        Dictionary with video metadata
    """
    cap = cv2.VideoCapture(video_path)
    
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {video_path}")
    
    info = {
        'frame_count': int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
        'fps': cap.get(cv2.CAP_PROP_FPS),
        'width': int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        'height': int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        'duration_sec': cap.get(cv2.CAP_PROP_FRAME_COUNT) / cap.get(cv2.CAP_PROP_FPS)
    }
    
    cap.release()
    return info


def ensure_dir(path: str) -> Path:
    """Create directory if it doesn't exist"""
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


class FrameReader:
    """Context manager for reading video frames"""
    
    def __init__(self, video_path: str):
        self.video_path = video_path
        self.cap = None
        
    def __enter__(self):
        self.cap = cv2.VideoCapture(self.video_path)
        if not self.cap.isOpened():
            raise ValueError(f"Cannot open video: {self.video_path}")
        return self
        
    def __exit__(self, *args):
        if self.cap:
            self.cap.release()
            
    def __iter__(self):
        frame_idx = 0
        while True:
            ret, frame = self.cap.read()
            if not ret:
                break
            yield frame_idx, frame
            frame_idx += 1
