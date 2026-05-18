"""
Sky Detector - Utility Functions
Drawing, annotation, and logging helpers.
"""

import cv2
import numpy as np
from datetime import datetime
from pathlib import Path


# Color scheme (BGR format for OpenCV)
COLORS = {
    "bird":          (0, 200, 255),    # orange
    "airplane/jet":  (255, 100, 100),  # blue
    "kite":          (100, 255, 100),  # green
    "drone":         (0, 0, 255),      # red
    "helicopter":    (255, 0, 200),    # magenta
    "default":       (200, 200, 200),  # gray
}


def get_color(label: str) -> tuple:
    """Get the annotation color for a given label."""
    return COLORS.get(label, COLORS["default"])


def draw_detections(frame: np.ndarray, detections: list, show_confidence: bool = True) -> np.ndarray:
    """
    Draw bounding boxes and labels on a frame.

    Args:
        frame: Image as numpy array (BGR).
        detections: List of Detection objects.
        show_confidence: Whether to show confidence percentage.

    Returns:
        Annotated copy of the frame.
    """
    annotated = frame.copy()

    for det in detections:
        x1, y1, x2, y2 = det.bbox
        color = get_color(det.label)

        # Draw bounding box
        thickness = 2 if det.is_aerial else 1
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, thickness)

        # Build label text
        text = det.label.upper()
        if show_confidence:
            text += f" {det.confidence:.0%}"

        if det.is_aerial:
            text = f"[AIR] {text}"

        # Draw label background
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.6
        font_thickness = 2
        (text_w, text_h), baseline = cv2.getTextSize(text, font, font_scale, font_thickness)

        label_y = max(y1 - 10, text_h + 10)
        cv2.rectangle(
            annotated,
            (x1, label_y - text_h - 5),
            (x1 + text_w + 5, label_y + 5),
            color,
            -1,  # filled
        )

        # Draw label text
        cv2.putText(
            annotated, text,
            (x1 + 2, label_y),
            font, font_scale,
            (0, 0, 0),  # black text on colored background
            font_thickness,
        )

    return annotated


def draw_stats_overlay(frame: np.ndarray, detections: list, fps: float = 0.0) -> np.ndarray:
    """
    Draw a stats overlay in the corner of the frame.

    Args:
        frame: Annotated image as numpy array.
        detections: List of Detection objects.
        fps: Current frames per second.

    Returns:
        Frame with stats overlay.
    """
    aerial_count = sum(1 for d in detections if d.is_aerial)
    total_count = len(detections)

    lines = [
        f"FPS: {fps:.1f}",
        f"Objects: {total_count}",
        f"Aerial: {aerial_count}",
        datetime.now().strftime("%H:%M:%S"),
    ]

    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.5
    y_offset = 25

    # Semi-transparent background
    overlay = frame.copy()
    cv2.rectangle(overlay, (5, 5), (160, 20 + y_offset * len(lines)), (0, 0, 0), -1)
    frame = cv2.addWeighted(overlay, 0.6, frame, 0.4, 0)

    for i, line in enumerate(lines):
        cv2.putText(
            frame, line,
            (10, 25 + i * y_offset),
            font, font_scale,
            (0, 255, 0),
            1,
        )

    return frame


def save_detection_log(detections: list, image_path: str, log_dir: str = "logs"):
    """
    Save detection results to a text log file.

    Args:
        detections: List of Detection objects.
        image_path: Path of the source image.
        log_dir: Directory to save log files.
    """
    log_path = Path(log_dir)
    log_path.mkdir(exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = log_path / f"detections_{timestamp}.txt"

    with open(log_file, "w") as f:
        f.write(f"Sky Detector Log\n")
        f.write(f"Timestamp: {datetime.now().isoformat()}\n")
        f.write(f"Source: {image_path}\n")
        f.write(f"Total detections: {len(detections)}\n")
        f.write(f"Aerial objects: {sum(1 for d in detections if d.is_aerial)}\n")
        f.write("-" * 50 + "\n\n")

        for i, det in enumerate(detections, 1):
            f.write(f"{i}. {det}\n")

    print(f"Log saved to: {log_file}")
    return str(log_file)
