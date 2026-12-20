"""
Sky Detector - Smart Object Filter
Separates real flying objects (birds, drones, planes) from cloud noise
using simple image properties — no neural network needed.

Flying objects are:
  - Darker than surroundings (they block light)
  - Sharp-edged (crisp silhouettes)
  - Small and compact
  - Roughly square or slightly elongated

Clouds are:
  - Bright and similar to sky
  - Soft/blurry edges
  - Large and spread out
  - Often very wide and flat
"""

import cv2
import numpy as np
from dataclasses import dataclass


@dataclass
class FilterResult:
    """Result of the smart filter analysis on a motion region."""
    is_object: bool           # True = likely a real object, False = likely cloud/noise
    brightness_ratio: float   # object brightness / surround brightness (lower = darker)
    edge_score: float         # edge sharpness (higher = sharper edges)
    compactness: float        # area / bounding box area (higher = more solid)
    aspect_ratio: float       # width / height
    score: float              # overall confidence score (0-1, higher = more likely object)
    reason: str               # why it was classified this way


class SmartFilter:
    """
    Filters motion detections to separate real objects from cloud noise.
    Uses brightness, edge sharpness, compactness, and aspect ratio.
    """

    def __init__(
        self,
        brightness_weight: float = 0.35,
        edge_weight: float = 0.35,
        compactness_weight: float = 0.15,
        aspect_weight: float = 0.15,
        score_threshold: float = 0.4,
        max_area: int = 50000,
    ):
        """
        Args:
            brightness_weight: How much darkness matters in scoring.
            edge_weight: How much edge sharpness matters.
            compactness_weight: How much shape compactness matters.
            aspect_weight: How much aspect ratio matters.
            score_threshold: Minimum score to count as a real object (0-1).
            max_area: Maximum area — anything bigger is probably a cloud.
        """
        self.brightness_weight = brightness_weight
        self.edge_weight = edge_weight
        self.compactness_weight = compactness_weight
        self.aspect_weight = aspect_weight
        self.score_threshold = score_threshold
        self.max_area = max_area

    def analyze(self, frame: np.ndarray, bbox: tuple, contour: np.ndarray = None) -> FilterResult:
        """
        Analyze a motion region and determine if it's a real object or cloud noise.

        Args:
            frame: Full video frame (BGR).
            bbox: (x1, y1, x2, y2) bounding box of the motion region.
            contour: Optional contour for compactness calculation.

        Returns:
            FilterResult with analysis.
        """
        x1, y1, x2, y2 = bbox
        w = x2 - x1
        h = y2 - y1
        frame_h, frame_w = frame.shape[:2]

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # --- 1. BRIGHTNESS RATIO ---
        # How much darker is the object compared to its surroundings?
        region = gray[y1:y2, x1:x2]
        if region.size == 0:
            return FilterResult(False, 1.0, 0.0, 0.0, 1.0, 0.0, "empty region")

        object_brightness = np.mean(region)

        # Sample surrounding area
        pad = max(w, h) * 2
        sx1 = max(0, x1 - pad)
        sy1 = max(0, y1 - pad)
        sx2 = min(frame_w, x2 + pad)
        sy2 = min(frame_h, y2 + pad)
        surround = gray[sy1:sy2, sx1:sx2]
        surround_brightness = np.mean(surround) if surround.size > 0 else 128

        if surround_brightness == 0:
            brightness_ratio = 1.0
        else:
            brightness_ratio = object_brightness / surround_brightness

        # Score: darker = higher score. Ratio of 0.7 = very dark object = score ~1.0
        # Ratio of 1.0 = same brightness = score ~0.0
        brightness_score = max(0.0, min(1.0, (1.0 - brightness_ratio) * 3.0))

        # --- 2. EDGE SHARPNESS ---
        # Real objects have crisp edges; clouds are blurry
        # Use Laplacian variance as a measure of sharpness
        if region.shape[0] >= 3 and region.shape[1] >= 3:
            laplacian = cv2.Laplacian(region, cv2.CV_64F)
            edge_score_raw = np.var(laplacian)
        else:
            edge_score_raw = 0

        # Normalize: typical sharp edge variance is 500+, clouds are <100
        edge_score = max(0.0, min(1.0, edge_score_raw / 500.0))

        # --- 3. COMPACTNESS ---
        # How solid/filled is the bounding box?
        # Birds are compact blobs, cloud edges are wispy
        bbox_area = w * h
        if contour is not None and bbox_area > 0:
            contour_area = cv2.contourArea(contour)
            compactness = contour_area / bbox_area
        else:
            compactness = 0.5  # assume moderate if no contour

        # Score: higher compactness = more likely object
        compactness_score = max(0.0, min(1.0, compactness * 1.5))

        # --- 4. ASPECT RATIO ---
        # Birds/drones are roughly square-ish (0.3 to 3.0)
        # Cloud movements tend to be very wide and flat
        if h > 0:
            aspect_ratio = w / h
        else:
            aspect_ratio = 10.0

        # Score: close to 1.0 = good, very extreme = bad
        if 0.3 <= aspect_ratio <= 3.0:
            aspect_score = 1.0
        elif 0.15 <= aspect_ratio <= 6.0:
            aspect_score = 0.5
        else:
            aspect_score = 0.1

        # --- 5. SIZE CHECK ---
        # Very large regions are almost certainly clouds
        area = w * h
        if area > self.max_area:
            return FilterResult(
                is_object=False,
                brightness_ratio=brightness_ratio,
                edge_score=edge_score,
                compactness=compactness,
                aspect_ratio=aspect_ratio,
                score=0.0,
                reason=f"too large ({area} > {self.max_area})",
            )

        # --- COMBINED SCORE ---
        score = (
            brightness_score * self.brightness_weight +
            edge_score * self.edge_weight +
            compactness_score * self.compactness_weight +
            aspect_score * self.aspect_weight
        )

        is_object = score >= self.score_threshold

        # Build reason string
        parts = []
        if brightness_score > 0.5:
            parts.append("dark")
        if edge_score > 0.5:
            parts.append("sharp")
        if compactness_score > 0.5:
            parts.append("solid")
        if aspect_score > 0.5:
            parts.append("compact")

        if is_object:
            reason = f"object ({', '.join(parts) if parts else 'marginal'})"
        else:
            anti_parts = []
            if brightness_score < 0.3:
                anti_parts.append("bright")
            if edge_score < 0.3:
                anti_parts.append("blurry")
            if compactness_score < 0.3:
                anti_parts.append("wispy")
            reason = f"cloud/noise ({', '.join(anti_parts) if anti_parts else 'low score'})"

        return FilterResult(
            is_object=is_object,
            brightness_ratio=brightness_ratio,
            edge_score=edge_score,
            compactness=compactness,
            aspect_ratio=aspect_ratio,
            score=score,
            reason=reason,
        )
