"""
Stage 2: closed-loop contrast analysis.

We see an object because its outline forms a complete, sharp loop against the
background. Clouds and branches mostly do not: cloud edges are soft gradients,
and branches are thin open lines. So for each contour we measure

  circularity  4*pi*area / perimeter^2   closed blobs ~0.2-0.7, wisps ~0
  solidity     area / convex hull area   solid shapes high, fragments low
  steepness    |mean(outside ring) - mean(inside)|   birds 15+, clouds < 8

and keep only contours that pass all three.

Two entry points:
  ContrastDetector.detect(frame)    scan the whole frame (pipeline "contrast")
  validate_region(frame, bbox)      check one motion region (pipeline "motion-contrast")
"""

from dataclasses import dataclass

import cv2
import numpy as np

_ELLIPSE5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
_ELLIPSE3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))


@dataclass
class ContrastThresholds:
    min_circularity: float = 0.15
    min_solidity: float = 0.3
    min_steepness: float = 5.0
    canny_low: int = 30
    canny_high: int = 100


@dataclass
class ContrastObject:
    bbox: tuple
    area: float
    center: tuple
    circularity: float
    solidity: float
    steepness: float
    contour: np.ndarray
    contrast_strength: float = 0.0   # mean gradient along the edge (full-frame mode only)

    @property
    def score(self) -> float:
        """0-1 confidence that this is a solid object, not clutter."""
        return 0.3 * self.circularity + 0.3 * self.solidity + 0.4 * min(self.steepness / 30.0, 1.0)


def edge_mask(gray: np.ndarray, t: ContrastThresholds, dilate_kernel=_ELLIPSE3) -> np.ndarray:
    """Canny edges, dilated and closed so near-complete outlines become loops."""
    edges = cv2.Canny(gray, t.canny_low, t.canny_high)
    edges = cv2.dilate(edges, dilate_kernel, iterations=1)
    return cv2.morphologyEx(edges, cv2.MORPH_CLOSE, _ELLIPSE5)


def _crop_around(image: np.ndarray, contour: np.ndarray, margin: int = 6):
    """Cut out the contour's surroundings, so its masks don't have to be frame-sized."""
    x, y, w, h = cv2.boundingRect(contour)
    x1, y1 = max(0, x - margin), max(0, y - margin)
    return image[y1:y + h + margin, x1:x + w + margin], contour - np.array([x1, y1], contour.dtype)


def measure_contour(gray: np.ndarray, contour: np.ndarray):
    """Return (area, circularity, solidity, steepness) or None for degenerate contours."""
    area = cv2.contourArea(contour)
    perimeter = cv2.arcLength(contour, closed=True)
    if perimeter == 0:
        return None
    circularity = 4 * np.pi * area / perimeter ** 2
    hull_area = cv2.contourArea(cv2.convexHull(contour))
    solidity = area / hull_area if hull_area > 0 else 0.0

    gray, contour = _crop_around(gray, contour)
    inside = np.zeros(gray.shape, np.uint8)
    cv2.drawContours(inside, [contour], -1, 255, -1)
    inner = gray[cv2.erode(inside, _ELLIPSE5) > 0]
    ring = gray[cv2.subtract(cv2.dilate(inside, _ELLIPSE5), inside) > 0]
    steepness = abs(float(ring.mean()) - float(inner.mean())) if inner.size and ring.size else 0.0
    return area, circularity, solidity, steepness


def _passes(m, t: ContrastThresholds) -> bool:
    _, circ, sol, steep = m
    return circ >= t.min_circularity and sol >= t.min_solidity and steep >= t.min_steepness


def validate_region(frame: np.ndarray, bbox: tuple, t: ContrastThresholds = ContrastThresholds()):
    """
    Look for a solid, sharp-edged object inside one motion region.

    Returns the best ContrastObject in full-frame coordinates, or None if the
    region is only clutter (branches, cloud edges, compression noise).
    """
    x1, y1, x2, y2 = bbox
    fh, fw = frame.shape[:2]
    pad = max(x2 - x1, y2 - y1, 10)
    px1, py1 = max(0, x1 - pad), max(0, y1 - pad)
    px2, py2 = min(fw, x2 + pad), min(fh, y2 + pad)
    crop = frame[py1:py2, px1:px2]
    if crop.size == 0:
        return None

    gray = cv2.GaussianBlur(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), (3, 3), 0)
    contours, _ = cv2.findContours(edge_mask(gray, t, _ELLIPSE5), cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    best = None
    for c in contours:
        if cv2.contourArea(c) < 10:
            continue
        m = measure_contour(gray, c)
        if m is None or not _passes(m, t):
            continue
        c_full = c + np.array([px1, py1])
        x, y, w, h = cv2.boundingRect(c_full)
        obj = ContrastObject((x, y, x + w, y + h), m[0], (x + w // 2, y + h // 2), m[1], m[2], m[3], c_full)
        if best is None or obj.score > best.score:
            best = obj
    return best


class ContrastDetector:
    """Scan the whole frame for closed-loop, sharp-edged objects (no motion needed)."""

    def __init__(self, thresholds: ContrastThresholds = ContrastThresholds(),
                 min_area: int = 15, max_area: int = 50000, min_contrast: float = 15.0):
        self.t = thresholds
        self.min_area = min_area
        self.max_area = max_area          # bigger than this is almost always cloud
        self.min_contrast = min_contrast  # mean Sobel gradient along the outline
        self.last_edges = None

    def detect(self, frame: np.ndarray) -> list[ContrastObject]:
        gray = cv2.GaussianBlur(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (3, 3), 0)
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        grad = cv2.convertScaleAbs(cv2.magnitude(gx, gy))

        edges = edge_mask(gray, self.t)
        self.last_edges = edges
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        objects = []
        for c in contours:
            if not self.min_area <= cv2.contourArea(c) <= self.max_area:
                continue
            m = measure_contour(gray, c)
            if m is None or not _passes(m, self.t):
                continue
            grad_crop, c_crop = _crop_around(grad, c)
            outline = np.zeros(grad_crop.shape, np.uint8)
            cv2.drawContours(outline, [c_crop], -1, 255, 2)
            strength = cv2.mean(grad_crop, mask=outline)[0]
            if strength < self.min_contrast:
                continue
            x, y, w, h = cv2.boundingRect(c)
            objects.append(ContrastObject((x, y, x + w, y + h), m[0], (x + w // 2, y + h // 2),
                                          m[1], m[2], m[3], c, strength))
        objects.sort(key=lambda o: o.contrast_strength, reverse=True)
        return objects
