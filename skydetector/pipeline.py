"""
The detection pipeline. Each mode is one of the approaches tried while building
this project (see docs/HISTORY.md); "motion-contrast" is the one that held up best.

  yolo              YOLO on the whole frame.                       (v0, drone model)
  motion            Motion regions, optionally classified by YOLO.  (v1)
  contrast          Closed-loop contrast edges on the whole frame.  (v4)
  hybrid            Contrast objects, plus motion regions that persist N frames. (v5)
  motion-contrast   Motion regions validated by contrast analysis.  (v6, default)

Every mode feeds the same tracker, so each detection carries a track ID, and
pipeline.tracks holds the flight paths. In every mode except "yolo", a classifier can
label tracks from padded crops; several looks are combined, so one bad crop doesn't
rename an object.
"""

from dataclasses import dataclass, field

import cv2
import numpy as np

from .camera import CameraMotion, apparent_size
from .contrast import ContrastDetector, ContrastThresholds, validate_region
from .motion import SENSITIVITY_PRESETS, MotionDetector
from .tracking import Track, Tracker

MODES = ("motion-contrast", "hybrid", "contrast", "motion", "yolo")
CAMERA_MODES = ("auto", "fixed", "moving")

# A track gets this many classifier looks in a row, then one every so often.
SETTLED_LOOKS = 5
RECHECK_FRAMES = 15


@dataclass
class Detection:
    bbox: tuple
    center: tuple
    score: float                 # pipeline confidence (0-1) before classification
    source: str                  # "motion", "contrast", "track" or "yolo"
    contour: np.ndarray | None = None
    label: str | None = None     # the track's label so far, from the classifier
    label_conf: float = 0.0
    track_id: int | None = None
    confirmed: bool = False      # the track has been seen in several frames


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
        camera: str = "auto",
    ):
        """
        Args:
            mode: One of MODES.
            sensitivity: Motion preset: low, medium, high or ultra.
            thresholds: Contrast thresholds. Defaults depend on mode.
            classifier: models.YoloModel used to label crops (optional).
            detector_model: models.YoloModel used on full frames in "yolo" mode.
            persist_frames: Frames an object must be seen in before its track is confirmed.
            max_classify: Cap on YOLO crop calls per frame.
            camera: "fixed", "moving" (panning, handheld, following something), or
                "auto" to work it out from the background.
        """
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        if mode == "yolo" and detector_model is None:
            raise ValueError("yolo mode needs detector_model")
        if camera not in CAMERA_MODES:
            raise ValueError(f"camera must be one of {CAMERA_MODES}")
        self.mode = mode
        self.camera = camera
        self.camera_motion = CameraMotion() if camera != "fixed" else None
        self.classifier = classifier
        self.detector_model = detector_model
        self.max_classify = max_classify
        if thresholds is None:
            # Validating a region that already moved can be looser than scanning blind.
            thresholds = (ContrastThresholds(0.1, 0.25, 3.0) if mode == "motion-contrast"
                          else ContrastThresholds())
        self.thresholds = thresholds
        self.contrast = ContrastDetector(thresholds)
        self.tracker = Tracker(persist_frames)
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

    @property
    def tracks(self) -> list[Track]:
        """Confirmed tracks that are still alive."""
        return self.tracker.confirmed

    @property
    def camera_moving(self) -> bool:
        return self.camera == "moving" or (self.camera == "auto" and self.camera_motion.moving)

    def process(self, frame: np.ndarray) -> list[Detection]:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        self._transform = None
        if self.camera_motion is not None:
            self._transform = self.camera_motion.update(gray, [t.bbox for t in self.tracker.tracks])

        dets = getattr(self, "_" + self.mode.replace("-", "_"))(frame)
        tracks = self.tracker.update([(d.bbox, d.center) for d in dets], self._transform)
        for d, t in zip(dets, tracks):
            size = apparent_size(gray, d.bbox)
            if size is not None:
                t.sizes.append(size)
            if self.mode == "yolo":
                t.vote(d.label, d.label_conf)
        if self.mode == "hybrid":
            # Too small for the contrast test: believe it once it has persisted.
            pairs = [(d, t) for d, t in zip(dets, tracks) if d.source == "contrast" or t.confirmed]
            dets, tracks = [d for d, _ in pairs], [t for _, t in pairs]
            self.stats.kept = len(dets)
        if self.classifier is not None and self.mode != "yolo":
            self._classify(frame, tracks)
        for d, t in zip(dets, tracks):
            d.track_id, d.confirmed = t.id, t.confirmed
            if self.mode != "yolo":
                d.label, d.label_conf = t.label, t.label_conf
        return dets

    def _classify(self, frame, tracks):
        """Spend the frame's YOLO budget on the tracks that have been looked at least."""
        now = self.tracker.frame
        due = [t for t in tracks if t.confirmed
               and (t.classified < SETTLED_LOOKS or now - t.last_classified >= RECHECK_FRAMES)]
        due.sort(key=lambda t: (t.classified, t.last_classified))
        for t in due[: self.max_classify]:
            t.vote(*(self.classifier.classify_crop(frame, t.bbox) or (None, 0.0)))
            t.last_classified = now

    def _detect_motion(self, frame):
        return self.motion.detect(frame, self._transform, self.camera_moving)

    # --- modes -----------------------------------------------------------

    def _yolo(self, frame):
        found = self.detector_model.detect(frame)
        self.stats = FrameStats(len(found), len(found))
        return [Detection(d.bbox, _center(d.bbox), d.confidence, "yolo", None, d.label, d.confidence)
                for d in found]

    def _motion(self, frame):
        regions = self._detect_motion(frame)
        self.stats = FrameStats(len(regions), len(regions))
        return [Detection(r.bbox, r.center, 1.0, "motion", r.contour) for r in regions]

    def _contrast(self, frame):
        objs = self.contrast.detect(frame)
        self.stats = FrameStats(len(objs), len(objs))
        return [Detection(o.bbox, o.center, o.score, "contrast", o.contour) for o in objs]

    def _hybrid(self, frame):
        objs = self.contrast.detect(frame)
        regions = self._detect_motion(frame)
        dets = [Detection(o.bbox, o.center, o.score, "contrast", o.contour) for o in objs]
        for r in regions:
            # Skip regions that a contrast object already covers.
            if not any(_overlaps(r.bbox, o.bbox) for o in objs):
                dets.append(Detection(r.bbox, r.center, 0.5, "track", None))
        self.stats = FrameStats(len(objs) + len(regions), len(dets), {"contrast": len(objs)})
        return dets

    def _motion_contrast(self, frame):
        regions = self._detect_motion(frame)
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
