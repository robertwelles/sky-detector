"""
Stage 3: YOLOv8 classification.

Two models are supported:

  coco   Stock Ultralytics YOLOv8 trained on COCO. Knows bird, airplane and
         kite, but has no drone class.
  drone  YOLOv8x fine-tuned for drones by doguilmak
         (https://github.com/doguilmak/Drone-Detection-YOLOv8x, MIT licence).
         One class: "drone". Downloaded on first use (~130 MB).

Any other value is treated as a path to your own .pt weights.
"""

import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np

DRONE_MODEL_URL = "https://huggingface.co/doguilmak/Drone-Detection-YOLOv8x/resolve/main/weight/best.pt"
WEIGHTS_DIR = Path("weights")
COCO_DEFAULT = "yolov8s.pt"

# COCO classes that can plausibly be in the sky.
AERIAL_LABELS = {"bird", "airplane", "kite", "drone"}
DISPLAY_NAMES = {"airplane": "airplane/jet"}


@dataclass
class YoloDetection:
    bbox: tuple
    label: str
    confidence: float

    @property
    def is_aerial(self) -> bool:
        return self.label.split("/")[0] in AERIAL_LABELS


def resolve_weights(name: str) -> str:
    """Map 'coco' / 'drone' / a path to a weights file, downloading the drone model if needed."""
    if name == "coco":
        return COCO_DEFAULT  # Ultralytics downloads stock weights by name
    if name == "drone":
        path = WEIGHTS_DIR / "drone_yolov8x.pt"
        if not path.exists():
            WEIGHTS_DIR.mkdir(exist_ok=True)
            print(f"Downloading drone model (~130 MB) from {DRONE_MODEL_URL}")
            urllib.request.urlretrieve(DRONE_MODEL_URL, path)
        return str(path)
    return name


class YoloModel:
    def __init__(self, weights: str = "coco", confidence: float = 0.25, aerial_only: bool = False):
        from ultralytics import YOLO  # imported lazily so motion/contrast modes work without torch

        self.model = YOLO(resolve_weights(weights))
        self.names = self.model.names
        self.confidence = confidence
        self.aerial_only = aerial_only

    def detect(self, image: np.ndarray) -> list[YoloDetection]:
        """Run on a full frame or crop. Results sorted by confidence, best first."""
        result = self.model(image, conf=self.confidence, verbose=False)[0]
        out = []
        for box in result.boxes:
            label = self.names.get(int(box.cls[0]), "unknown")
            det = YoloDetection(
                tuple(int(v) for v in box.xyxy[0].tolist()),
                DISPLAY_NAMES.get(label, label),
                float(box.conf[0]),
            )
            if self.aerial_only and not det.is_aerial:
                continue
            out.append(det)
        out.sort(key=lambda d: d.confidence, reverse=True)
        return out

    def classify_crop(self, frame: np.ndarray, bbox: tuple, min_size: int = 64):
        """
        Classify the object in bbox. The crop is padded (YOLO needs context
        around a 10-pixel bird) and grown to at least min_size x min_size.
        Returns (label, confidence) or None.
        """
        fh, fw = frame.shape[:2]
        x1, y1, x2, y2 = bbox
        pad = max(x2 - x1, y2 - y1, 40)
        cx1, cy1, cx2, cy2 = max(0, x1 - pad), max(0, y1 - pad), min(fw, x2 + pad), min(fh, y2 + pad)
        if cx2 - cx1 < min_size:
            extra = (min_size - (cx2 - cx1)) // 2
            cx1, cx2 = max(0, cx1 - extra), min(fw, cx2 + extra)
        if cy2 - cy1 < min_size:
            extra = (min_size - (cy2 - cy1)) // 2
            cy1, cy2 = max(0, cy1 - extra), min(fh, cy2 + extra)
        crop = frame[cy1:cy2, cx1:cx2]
        if crop.size == 0:
            return None
        dets = self.detect(crop)
        return (dets[0].label, dets[0].confidence) if dets else None
