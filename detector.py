"""
Sky Detector - Core Detection Engine
Uses YOLOv8 to detect and classify aerial objects in images/video frames.
"""

from ultralytics import YOLO
import numpy as np
from dataclasses import dataclass


# Aerial-relevant classes from the COCO dataset (class_id: label)
AERIAL_CLASSES = {
    0: "person",        # useful for paragliders, parachutists
    14: "bird",
    15: "cat",          # filter out — not aerial
    16: "dog",          # filter out — not aerial
    4: "airplane",
    6: "bus",           # occasionally misclassified, useful for filtering
    33: "kite",
    63: "laptop",       # drone misclassification candidate
}

# Classes we actually care about for aerial detection
SKY_OBJECT_LABELS = {"bird", "airplane", "kite"}

# Custom label mappings for post-processing
# YOLO doesn't know "drone" or "helicopter" natively — we handle those later
CUSTOM_LABELS = {
    "airplane": "airplane/jet",
}


@dataclass
class Detection:
    """Represents a single detected object."""
    bbox: tuple          # (x1, y1, x2, y2) bounding box
    label: str           # class label
    confidence: float    # 0.0 to 1.0
    is_aerial: bool      # whether this is a sky-relevant object

    def __str__(self):
        status = "AERIAL" if self.is_aerial else "ground"
        return f"[{status}] {self.label} ({self.confidence:.1%}) at {self.bbox}"


class SkyDetector:
    """Main detection engine for aerial object recognition."""

    def __init__(self, model_path: str = "yolov8n.pt", confidence_threshold: float = 0.35):
        """
        Initialize the detector.

        Args:
            model_path: Path to YOLO model weights. Options:
                - 'yolov8n.pt' (nano - fastest, least accurate)
                - 'yolov8s.pt' (small - good balance)
                - 'yolov8m.pt' (medium - more accurate, slower)
                - 'yolov8l.pt' (large - high accuracy)
                - 'yolov8x.pt' (extra large - best accuracy, slowest)
            confidence_threshold: Minimum confidence to report a detection.
        """
        print(f"Loading YOLO model: {model_path}...")
        self.model = YOLO(model_path)
        self.confidence_threshold = confidence_threshold
        self.class_names = self.model.names  # full COCO label map
        print(f"Model loaded. {len(self.class_names)} classes available.")

    def detect(self, frame: np.ndarray, aerial_only: bool = False) -> list[Detection]:
        """
        Run detection on a single image/frame.

        Args:
            frame: Image as a numpy array (BGR or RGB).
            aerial_only: If True, only return aerial-relevant detections.

        Returns:
            List of Detection objects.
        """
        results = self.model(frame, verbose=False)[0]
        detections = []

        for box in results.boxes:
            conf = float(box.conf[0])
            if conf < self.confidence_threshold:
                continue

            class_id = int(box.cls[0])
            label = self.class_names.get(class_id, f"unknown_{class_id}")

            # Apply custom label mappings
            display_label = CUSTOM_LABELS.get(label, label)

            # Determine if this is an aerial object
            is_aerial = label in SKY_OBJECT_LABELS

            # Get bounding box coordinates
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            bbox = (int(x1), int(y1), int(x2), int(y2))

            detection = Detection(
                bbox=bbox,
                label=display_label,
                confidence=conf,
                is_aerial=is_aerial,
            )

            if aerial_only and not is_aerial:
                continue

            detections.append(detection)

        # Sort by confidence (highest first)
        detections.sort(key=lambda d: d.confidence, reverse=True)
        return detections

    def detect_from_path(self, image_path: str, aerial_only: bool = False) -> list[Detection]:
        """
        Run detection on an image file.

        Args:
            image_path: Path to the image file.
            aerial_only: If True, only return aerial-relevant detections.

        Returns:
            List of Detection objects.
        """
        import cv2
        frame = cv2.imread(image_path)
        if frame is None:
            raise FileNotFoundError(f"Could not load image: {image_path}")
        return self.detect(frame, aerial_only=aerial_only)
