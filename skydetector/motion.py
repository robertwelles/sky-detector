"""
Stage 1: motion detection.

Finds anything that moves between frames. Cheap, catches objects only a few pixels
wide, but also fires on swaying branches and drifting clouds, which is why later
stages validate each region.

  fixed camera    MOG2 background model (or plain frame differencing).
  moving camera   Earlier frames are shifted to line up with the current one (see
                  camera.py), then differenced. Whatever still differs moved on its
                  own. MOG2 can't do this: it learns one background per pixel.
"""

from collections import deque
from dataclasses import dataclass

import cv2
import numpy as np

from .camera import IDENTITY, compose


@dataclass
class MotionRegion:
    bbox: tuple           # (x1, y1, x2, y2)
    area: float           # contour area in pixels
    center: tuple         # (cx, cy)
    contour: np.ndarray


# Presets used by the CLI's --sensitivity flag and the +/- keys.
SENSITIVITY_PRESETS = {
    "low":    {"min_area": 500, "threshold": 40, "blur_size": 25},
    "medium": {"min_area": 150, "threshold": 25, "blur_size": 21},
    "high":   {"min_area": 50,  "threshold": 15, "blur_size": 15},
    "ultra":  {"min_area": 20,  "threshold": 10, "blur_size": 11},
}


class MotionDetector:
    WARMUP_FRAMES = 2
    RELEARN_FRAMES = 10       # MOG2 frames needed after the camera stops
    COMPARE_GAP = 3           # moving camera: compare with 3 and 6 frames ago

    def __init__(
        self,
        min_area: int = 50,
        blur_size: int = 21,
        threshold: int = 25,
        dilate_iterations: int = 3,
        use_background_subtractor: bool = True,
        history: int = 200,
        var_threshold: int = 40,
        dark_only: bool = False,
    ):
        """
        Args:
            min_area: Smallest region (px) that counts as motion.
            blur_size: Gaussian blur kernel (odd). Bigger = less noise.
            threshold: Pixel difference threshold (frame differencing only).
            dilate_iterations: Grows regions so nearby blobs merge.
            use_background_subtractor: MOG2 (better for a fixed camera) instead
                of differencing consecutive frames.
            history, var_threshold: MOG2 settings.
            dark_only: Keep only regions darker than the sky around them.
                Flying objects block light, so they show up as silhouettes.
        """
        self.min_area = min_area
        self.blur_size = blur_size
        self.threshold = threshold
        self.dilate_iterations = dilate_iterations
        self.use_bg_sub = use_background_subtractor
        self.history = history
        self.var_threshold = var_threshold
        self.dark_only = dark_only
        self.last_mask = None
        self.reset()

    @classmethod
    def from_preset(cls, name: str, **kwargs) -> "MotionDetector":
        return cls(**SENSITIVITY_PRESETS[name], **kwargs)

    def reset(self):
        """Forget the background model / previous frame."""
        self.prev_gray = None
        self.frames_seen = 0
        self.recent = deque(maxlen=2 * self.COMPARE_GAP)   # (gray, transform to the latest frame)
        self._reset_background()

    def _reset_background(self):
        self.bg_frames = 0
        self.bg_subtractor = (
            cv2.createBackgroundSubtractorMOG2(
                history=self.history, varThreshold=self.var_threshold, detectShadows=False
            )
            if self.use_bg_sub
            else None
        )

    def _mask(self, gray: np.ndarray) -> np.ndarray:
        gray = cv2.GaussianBlur(gray, (self.blur_size, self.blur_size), 0)

        if self.use_bg_sub:
            mask = self.bg_subtractor.apply(gray)
            self.bg_frames += 1
        else:
            if self.prev_gray is None:
                self.prev_gray = gray
                return np.zeros_like(gray)
            delta = cv2.absdiff(self.prev_gray, gray)
            self.prev_gray = gray
            _, mask = cv2.threshold(delta, self.threshold, 255, cv2.THRESH_BINARY)
        return self._clean(mask, self.dilate_iterations)

    @staticmethod
    def _clean(mask, dilate_iterations):
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        mask = cv2.dilate(mask, kernel, iterations=dilate_iterations)
        return cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

    def _aligned_mask(self, gray: np.ndarray) -> np.ndarray:
        """
        Pixels that differ from both 3 and 6 frames ago once those are aligned to
        this frame. Requiring both leaves the object where it is now and removes
        the ghost at each place it used to be.
        """
        if len(self.recent) < 2 * self.COMPARE_GAP:
            return np.zeros_like(gray)
        h, w = gray.shape
        moved = None
        for old, m in (self.recent[0], self.recent[self.COMPARE_GAP]):
            aligned = cv2.warpAffine(old, m, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            inside = cv2.warpAffine(np.full_like(old, 255), m, (w, h), flags=cv2.INTER_NEAREST)
            # Alignment is good to about a pixel, so allow one pixel's worth of
            # brightness change wherever the background itself has an edge.
            slope = cv2.morphologyEx(aligned, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
            diff = cv2.subtract(cv2.absdiff(gray, aligned), slope)
            diff[cv2.erode(inside, np.ones((9, 9), np.uint8)) == 0] = 0
            moved = diff if moved is None else cv2.min(moved, diff)
        _, mask = cv2.threshold(moved, self.threshold, 255, cv2.THRESH_BINARY)
        return self._clean(mask, self.dilate_iterations)

    def detect(self, frame: np.ndarray, camera: np.ndarray | None = None,
               moving: bool = False) -> list[MotionRegion]:
        """
        Return moving regions in this frame, largest first.

        camera: transform from the previous frame to this one (see camera.CameraMotion).
        moving: the camera is moving, so compare aligned frames instead of using MOG2.
        """
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        self.frames_seen += 1
        aligned_mask = None
        if camera is not None:
            for item in self.recent:
                item[1] = compose(camera, item[1])
            soft = cv2.GaussianBlur(gray, (5, 5), 0)
            relearning = self.use_bg_sub and self.frames_seen > self.RELEARN_FRAMES \
                and self.bg_frames < self.RELEARN_FRAMES
            if moving or relearning:
                aligned_mask = self._aligned_mask(soft)
            self.recent.append([soft, IDENTITY.copy()])

        if moving and self.bg_frames:
            self._reset_background()         # what MOG2 learned is no longer in place
        mask = None if moving else self._mask(gray)
        if aligned_mask is not None:
            mask = aligned_mask
        self.last_mask = mask
        if self.frames_seen <= self.WARMUP_FRAMES:
            return []  # MOG2 marks the whole first frame as foreground
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        regions = []
        for contour in contours:
            area = cv2.contourArea(contour)
            if area < self.min_area:
                continue
            x, y, w, h = cv2.boundingRect(contour)
            if self.dark_only and not self._is_darker_than_surroundings(gray, x, y, w, h):
                continue
            regions.append(MotionRegion((x, y, x + w, y + h), area, (x + w // 2, y + h // 2), contour))

        regions.sort(key=lambda r: r.area, reverse=True)
        return regions

    @staticmethod
    def _is_darker_than_surroundings(gray, x, y, w, h) -> bool:
        """
        Adaptive darkness test. Against bright blue sky the object must be
        clearly darker (ratio <= 0.88); against dim cloud any darkening counts
        (ratio <= 1.0). The threshold is interpolated between the two.
        """
        fh, fw = gray.shape
        obj = gray[y:y + h, x:x + w]
        pad = max(w, h)
        surround = gray[max(0, y - pad):min(fh, y + h + pad), max(0, x - pad):min(fw, x + w + pad)]
        if obj.size == 0 or surround.size == 0:
            return False
        sb = float(np.mean(surround))
        if sb == 0:
            return False
        t = min(1.0, max(0.0, (sb - 80.0) / (220.0 - 80.0)))
        limit = 1.0 + t * (0.88 - 1.0)
        return float(np.mean(obj)) / sb <= limit
