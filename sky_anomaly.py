"""
Sky Detector - Sky Color Anomaly Detection (v2)
Detects objects that don't match sky colors.
Can use a trained sky model for much better accuracy across all conditions.
"""

import cv2
import numpy as np
from dataclasses import dataclass


@dataclass
class SkyAnomaly:
    """Represents a detected non-sky region."""
    bbox: tuple           # (x1, y1, x2, y2)
    area: int             # pixel area
    center: tuple         # (cx, cy) center point
    avg_brightness: float # average brightness of the region
    contour: np.ndarray   # raw contour data

    def __str__(self):
        return f"Anomaly at {self.center}, area={self.area}, brightness={self.avg_brightness:.0f}"


class SkyAnomalyDetector:
    """
    Detects objects in the sky by finding pixels that don't match
    expected sky colors. Supports both adaptive mode and trained sky model.
    """

    def __init__(
        self,
        min_area: int = 30,
        blur_size: int = 5,
        dilate_iterations: int = 2,
        sky_model=None,
        tolerance: float = 2.5,
        adaptive_sky: bool = True,
        sky_sample_ratio: float = 0.3,
        anomaly_std_multiplier: float = 2.5,
        max_brightness: int = 255,
    ):
        self.min_area = min_area
        self.blur_size = blur_size
        self.dilate_iterations = dilate_iterations
        self.sky_model = sky_model
        self.tolerance = tolerance
        self.adaptive_sky = adaptive_sky
        self.sky_sample_ratio = sky_sample_ratio
        self.anomaly_std_multiplier = anomaly_std_multiplier
        self.max_brightness = max_brightness

    def _get_sky_mask_model(self, frame: np.ndarray) -> np.ndarray:
        """Create sky mask using the trained sky model."""
        return self.sky_model.get_sky_mask(frame, tolerance=self.tolerance)

    def _get_sky_mask_adaptive(self, hsv: np.ndarray) -> np.ndarray:
        """Create sky mask by learning from the top of the frame."""
        h, w = hsv.shape[:2]
        sample_h = int(h * self.sky_sample_ratio)
        sky_sample = hsv[:sample_h, :, :]

        mean_h = np.mean(sky_sample[:, :, 0])
        mean_s = np.mean(sky_sample[:, :, 1])
        mean_v = np.mean(sky_sample[:, :, 2])

        std_h = max(np.std(sky_sample[:, :, 0]), 5)
        std_s = max(np.std(sky_sample[:, :, 1]), 5)
        std_v = max(np.std(sky_sample[:, :, 2]), 5)

        m = self.anomaly_std_multiplier

        lower = np.array([
            max(0, mean_h - m * std_h),
            max(0, mean_s - m * std_s),
            max(0, mean_v - m * std_v),
        ], dtype=np.uint8)

        upper = np.array([
            min(180, mean_h + m * std_h),
            min(255, mean_s + m * std_s),
            min(255, mean_v + m * std_v),
        ], dtype=np.uint8)

        sky_mask = cv2.inRange(hsv, lower, upper)
        return sky_mask

    def detect(self, frame: np.ndarray) -> list[SkyAnomaly]:
        """Detect non-sky objects in the frame."""
        blurred = cv2.GaussianBlur(frame, (self.blur_size, self.blur_size), 0)

        if self.sky_model:
            sky_mask = self._get_sky_mask_model(blurred)
        else:
            hsv = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)
            sky_mask = self._get_sky_mask_adaptive(hsv)

        anomaly_mask = cv2.bitwise_not(sky_mask)

        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        anomaly_mask = cv2.morphologyEx(anomaly_mask, cv2.MORPH_OPEN, kernel)
        anomaly_mask = cv2.dilate(anomaly_mask, kernel, iterations=self.dilate_iterations)
        anomaly_mask = cv2.morphologyEx(anomaly_mask, cv2.MORPH_CLOSE, kernel)

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        contours, _ = cv2.findContours(anomaly_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        anomalies = []
        for contour in contours:
            area = cv2.contourArea(contour)
            if area < self.min_area:
                continue

            x, y, w, h = cv2.boundingRect(contour)
            cx = x + w // 2
            cy = y + h // 2

            region = gray[y:y+h, x:x+w]
            avg_brightness = np.mean(region) if region.size > 0 else 0

            # Skip regions that are too bright (likely cloud edges or glare)
            if avg_brightness > self.max_brightness:
                continue

            anomaly = SkyAnomaly(
                bbox=(x, y, x + w, y + h),
                area=area,
                center=(cx, cy),
                avg_brightness=avg_brightness,
                contour=contour,
            )
            anomalies.append(anomaly)

        anomalies.sort(key=lambda a: a.area, reverse=True)
        return anomalies

    def get_anomaly_mask(self, frame: np.ndarray) -> np.ndarray:
        """Get the raw anomaly mask for visualization."""
        blurred = cv2.GaussianBlur(frame, (self.blur_size, self.blur_size), 0)

        if self.sky_model:
            sky_mask = self._get_sky_mask_model(blurred)
        else:
            hsv = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)
            sky_mask = self._get_sky_mask_adaptive(hsv)

        anomaly_mask = cv2.bitwise_not(sky_mask)

        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        anomaly_mask = cv2.morphologyEx(anomaly_mask, cv2.MORPH_OPEN, kernel)
        anomaly_mask = cv2.dilate(anomaly_mask, kernel, iterations=self.dilate_iterations)
        anomaly_mask = cv2.morphologyEx(anomaly_mask, cv2.MORPH_CLOSE, kernel)

        return anomaly_mask
