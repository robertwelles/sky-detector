"""
The detection pipeline. Each mode is one of the approaches tried while building
this project (see docs/HISTORY.md); "motion-contrast" is the one that held up best.

  yolo              YOLO on the whole frame.                       (v0, drone model)
  motion            Motion regions, optionally classified by YOLO.  (v1)
  contrast          Closed-loop contrast edges on the whole frame.  (v4)
  hybrid            Contrast objects, plus motion regions that persist N frames. (v5)
  motion-contrast   Motion regions validated by contrast analysis.  (v6, default)

In every mode except "yolo", a classifier can label each detection from a
padded crop around it.
"""

from dataclasses import dataclass, field

import cv2
import numpy as np

from .contrast import ContrastDetector, ContrastThresholds, validate_region
from .motion import SENSITIVITY_PRESETS, MotionDetector
from .tracking import PersistenceTracker

MODES = ("motion-contrast", "hybrid", "contrast", "motion", "yolo")


@dataclass
class Detection:
    bbox: tuple
    center: tuple
    score: float                 # pipeline confidence (0-1) before classification
    source: str                  # "motion", "contrast", "track" or "yolo"
    contour: np.ndarray | None = None
    label: str | None = None     # set by the classifier
    label_conf: float = 0.0
    track_id: int | None = None


@dataclass
class FrameStats:
    candidates: int = 0          # raw regions before validation
    kept: int = 0
    extra: dict = field(default_factory=dict)


class Pipeline:
    def __init__(
        self,
        mode: str = "motion-contrast",
        sensitivity: str = "high",
        thresholds: ContrastThresholds | None = None,
        classifier=None,
        detector_model=None,
        persist_frames: int = 3,
        max_classify: int = 5,
    ):
        """
        Args:
            mode: One of MODES.
            sensitivity: Motion preset: low, medium, high or ultra.
            thresholds: Contrast thresholds. Defaults depend on mode.
            classifier: models.YoloModel used to label crops (optional).
            detector_model: models.YoloModel used on full frames in "yolo" mode.
            persist_frames: Frames a bare motion region must persist ("hybrid").
            max_classify: Cap on YOLO crop calls per frame.
        """
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        if mode == "yolo" and detector_model is None:
            raise ValueError("yolo mode needs detector_model")
        self.mode = mode
        self.classifier = classifier
        self.detector_model = detector_model
        self.max_classify = max_classify
        if thresholds is None:
            # Validating a region that already moved can be looser than scanning blind.
            thresholds = (ContrastThresholds(0.1, 0.25, 3.0) if mode == "motion-contrast"
                          else ContrastThresholds())
        self.thresholds = thresholds
        self.contrast = ContrastDetector(thresholds)
        self.tracker = PersistenceTracker(persist_frames)
        self.set_sensitivity(sensitivity)
        self.stats = FrameStats()

    def set_sensitivity(self, name: str):
        self.sensitivity = name
        self.motion = MotionDetector.from_preset(name)

    def step_sensitivity(self, delta: int):
        names = list(SENSITIVITY_PRESETS)
        i = min(max(names.index(self.sensitivity) + delta, 0), len(names) - 1)
        if names[i] != self.sensitivity:
            self.set_sensitivity(names[i])

    def process(self, frame: np.ndarray) -> list[Detection]:
        dets = getattr(self, "_" + self.mode.replace("-", "_"))(frame)
        if self.classifier is not None and self.mode != "yolo":
            for d in dets[: self.max_classify]:
                result = self.classifier.classify_crop(frame, d.bbox)
                if result:
                    d.label, d.label_conf = result
        return dets

    # --- modes -----------------------------------------------------------

    def _yolo(self, frame):
        found = self.detector_model.detect(frame)
        self.stats = FrameStats(len(found), len(found))
        return [Detection(d.bbox, _center(d.bbox), d.confidence, "yolo", None, d.label, d.confidence)
                for d in found]

    def _motion(self, frame):
        regions = self.motion.detect(frame)
        self.stats = FrameStats(len(regions), len(regions))
        return [Detection(r.bbox, r.center, 1.0, "motion", r.contour) for r in regions]

    def _contrast(self, frame):
        objs = self.contrast.detect(frame)
        self.stats = FrameStats(len(objs), len(objs))
        return [Detection(o.bbox, o.center, o.score, "contrast", o.contour) for o in objs]

    def _hybrid(self, frame):
        objs = self.contrast.detect(frame)
        regions = self.motion.detect(frame)
        confirmed = self.tracker.update([(r.bbox, r.center) for r in regions])
        dets = [Detection(o.bbox, o.center, o.score, "contrast", o.contour) for o in objs]
        for bbox, center, tid in confirmed:
            # Skip tracks that a contrast object already covers.
            if not any(_overlaps(bbox, d.bbox) for d in dets):
                dets.append(Detection(bbox, center, 0.5, "track", None, track_id=tid))
        self.stats = FrameStats(len(objs) + len(regions), len(dets),
                                {"contrast": len(objs), "tracked": len(confirmed)})
        return dets

    def _motion_contrast(self, frame):
        regions = self.motion.detect(frame)
        dets = []
        for r in regions:
            obj = validate_region(frame, r.bbox, self.thresholds)
            if obj is not None:
                dets.append(Detection(r.bbox, r.center, obj.score, "motion", obj.contour))
        self.stats = FrameStats(len(regions), len(dets))
        return dets


def _center(b):
    return ((b[0] + b[2]) // 2, (b[1] + b[3]) // 2)


def _overlaps(a, b):
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def resize_to_width(frame: np.ndarray, width: int) -> np.ndarray:
    h, w = frame.shape[:2]
    if width and w > width:
        frame = cv2.resize(frame, (width, int(h * width / w)), interpolation=cv2.INTER_AREA)
    return frame
