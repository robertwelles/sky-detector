"""
Sky Detector - Motion Detection Module
Detects moving objects by comparing consecutive video frames.
Works as Stage 1 in the two-stage detection pipeline:
  Stage 1 (this): Find anything moving → bounding boxes around motion
  Stage 2 (YOLO): Crop those regions → classify what the object is
"""

import cv2
import numpy as np
from dataclasses import dataclass


@dataclass
class MotionRegion:
    """Represents a detected region of motion."""
    bbox: tuple           # (x1, y1, x2, y2)
    area: int             # pixel area of the motion region
    center: tuple         # (cx, cy) center point
    contour: np.ndarray   # raw contour data

    def __str__(self):
        return f"Motion at {self.center}, area={self.area}, bbox={self.bbox}"


class MotionDetector:
    """
    Detects motion between consecutive frames using background subtraction
    and frame differencing.
    """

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
        darkness_threshold: float = 0.8,
    ):
        """
        Args:
            min_area: Minimum pixel area to count as motion (filters noise).
                      Lower = more sensitive. 50 catches very small dots.
            blur_size: Gaussian blur kernel size (must be odd). Higher = less noise.
            threshold: Brightness threshold for frame difference. Lower = more sensitive.
            dilate_iterations: How much to expand detected regions. Helps merge nearby motion.
            use_background_subtractor: Use MOG2 background subtractor (better for
                                        stationary cameras with gradual lighting changes).
            history: Number of frames for background model (MOG2 only).
            var_threshold: Variance threshold for background model (MOG2 only).
            dark_only: If True, only detect objects darker than the surrounding sky.
                       Flying objects block light and appear as dark silhouettes.
            darkness_threshold: How much darker the object must be compared to its
                                surroundings (0.0–1.0). Lower = must be much darker.
                                0.8 means object must be at most 80% brightness of surroundings.
        """
        self.min_area = min_area
        self.blur_size = blur_size
        self.threshold = threshold
        self.dilate_iterations = dilate_iterations
        self.use_bg_sub = use_background_subtractor
        self.dark_only = dark_only
        self.darkness_threshold = darkness_threshold

        # Previous frame for simple differencing
        self.prev_gray = None

        # MOG2 background subtractor (learns what's "background" over time)
        if self.use_bg_sub:
            self.bg_subtractor = cv2.createBackgroundSubtractorMOG2(
                history=history,
                varThreshold=var_threshold,
                detectShadows=False,
            )

    def detect(self, frame: np.ndarray) -> list[MotionRegion]:
        """
        Detect motion regions in the current frame.

        Args:
            frame: Current video frame (BGR numpy array).

        Returns:
            List of MotionRegion objects for each detected motion area.
        """
        # Convert to grayscale
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (self.blur_size, self.blur_size), 0)

        if self.use_bg_sub:
            # Background subtraction method
            mask = self.bg_subtractor.apply(gray)
        else:
            # Simple frame differencing method
            if self.prev_gray is None:
                self.prev_gray = gray
                return []

            # Compute absolute difference between current and previous frame
            delta = cv2.absdiff(self.prev_gray, gray)
            self.prev_gray = gray

            # Threshold the difference
            _, mask = cv2.threshold(delta, self.threshold, 255, cv2.THRESH_BINARY)

        # Dilate to fill gaps and merge nearby regions
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        mask = cv2.dilate(mask, kernel, iterations=self.dilate_iterations)

        # Optional: remove small noise with morphological opening
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

        # Find contours of moving regions
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        regions = []
        for contour in contours:
            area = cv2.contourArea(contour)
            if area < self.min_area:
                continue

            x, y, w, h = cv2.boundingRect(contour)
            cx = x + w // 2
            cy = y + h // 2

            # Dark object filter: only keep regions darker than surroundings
            if self.dark_only:
                frame_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                frame_h, frame_w = frame_gray.shape

                # Get average brightness of the detected region
                region_crop = frame_gray[y:y+h, x:x+w]
                if region_crop.size == 0:
                    continue
                object_brightness = np.mean(region_crop)

                # Get average brightness of the surrounding area (3x the box size)
                pad = max(w, h)
                sx1 = max(0, x - pad)
                sy1 = max(0, y - pad)
                sx2 = min(frame_w, x + w + pad)
                sy2 = min(frame_h, y + h + pad)
                surround_crop = frame_gray[sy1:sy2, sx1:sx2]

                if surround_crop.size == 0:
                    continue
                surround_brightness = np.mean(surround_crop)

                if surround_brightness == 0:
                    continue

                # Adaptive darkness threshold:
                # Bright background (blue sky, ~200): use stricter threshold (0.90)
                #   → object must be noticeably darker
                # Dim background (white cloud, ~150): use looser threshold (0.98)
                #   → even a slight darkness difference counts
                # This scales linearly between the two extremes
                #
                # surround_brightness 255 (bright sky)  → threshold ~0.88
                # surround_brightness 200 (blue sky)    → threshold ~0.91
                # surround_brightness 150 (light cloud) → threshold ~0.95
                # surround_brightness 100 (dark cloud)  → threshold ~0.98

                bright_threshold = 0.88   # strict — for bright blue sky
                dim_threshold = 1.0       # fully permissive — for clouds/overcast
                bright_ref = 220.0        # brightness we consider "bright sky"
                dim_ref = 80.0            # brightness we consider "dim/cloudy"

                # Clamp surround brightness to reference range
                t = (surround_brightness - dim_ref) / (bright_ref - dim_ref)
                t = max(0.0, min(1.0, t))

                # Interpolate: bright background → strict, dim background → loose
                adaptive_threshold = dim_threshold + t * (bright_threshold - dim_threshold)

                ratio = object_brightness / surround_brightness
                if ratio > adaptive_threshold:
                    continue  # object is too bright — probably cloud or glare

            region = MotionRegion(
                bbox=(x, y, x + w, y + h),
                area=area,
                center=(cx, cy),
                contour=contour,
            )
            regions.append(region)

        # Sort by area (largest first)
        regions.sort(key=lambda r: r.area, reverse=True)
        return regions

    def get_motion_mask(self, frame: np.ndarray) -> np.ndarray:
        """
        Get the raw motion mask for visualization.
        White pixels = motion detected, black = no motion.

        Args:
            frame: Current video frame (BGR).

        Returns:
            Binary mask (grayscale numpy array).
        """
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (self.blur_size, self.blur_size), 0)

        if self.use_bg_sub:
            mask = self.bg_subtractor.apply(gray)
        else:
            if self.prev_gray is None:
                self.prev_gray = gray
                return np.zeros_like(gray)

            delta = cv2.absdiff(self.prev_gray, gray)
            self.prev_gray = gray.copy()
            _, mask = cv2.threshold(delta, self.threshold, 255, cv2.THRESH_BINARY)

        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        mask = cv2.dilate(mask, kernel, iterations=self.dilate_iterations)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

        return mask

    def reset(self):
        """Reset the detector state (clear background model / previous frame)."""
        self.prev_gray = None
        if self.use_bg_sub:
            self.bg_subtractor = cv2.createBackgroundSubtractorMOG2(
                history=200,
                varThreshold=40,
                detectShadows=False,
            )
