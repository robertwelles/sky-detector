"""
Sky Detector - Contrast Edge Detector
Finds flying objects by detecting closed-loop contrast edges.

How it works:
  1. Find edges where pixel colors sharply contrast with neighbors
  2. Analyze edge shapes — closed loops = solid objects (birds, drones, planes)
  3. Open lines / large gradients = clouds, sky boundaries → filtered out

This mimics how vision works: we see objects because their edges
form complete outlines against the background.
"""

import cv2
import numpy as np
from dataclasses import dataclass


@dataclass
class ContrastObject:
    """A detected object defined by its closed contrast contour."""
    bbox: tuple              # (x1, y1, x2, y2)
    area: int                # pixel area inside the contour
    perimeter: float         # length of the contour edge
    center: tuple            # (cx, cy)
    circularity: float       # how close to a perfect circle (1.0 = circle)
    solidity: float          # area / convex hull area (1.0 = perfectly solid)
    contrast_strength: float # average edge intensity along the contour
    edge_steepness: float    # how sharp the edge boundary is (high = close/sharp, low = distant/gradual)
    contour: np.ndarray      # raw contour data

    def __str__(self):
        return (f"Object at {self.center}, area={self.area}, "
                f"circularity={self.circularity:.2f}, solidity={self.solidity:.2f}, "
                f"contrast={self.contrast_strength:.0f}, steepness={self.edge_steepness:.1f}")


class ContrastDetector:
    """
    Detects objects by finding closed-loop contrast edges in the frame.
    """

    def __init__(
        self,
        min_area: int = 15,
        max_area: int = 50000,
        min_circularity: float = 0.15,
        min_solidity: float = 0.3,
        min_contrast: float = 15.0,
        min_edge_steepness: float = 5.0,
        canny_low: int = 30,
        canny_high: int = 100,
        blur_size: int = 3,
        dilate_iterations: int = 1,
        close_gaps: bool = True,
        close_kernel_size: int = 5,
    ):
        """
        Args:
            min_area: Minimum contour area in pixels.
            max_area: Maximum contour area (larger = probably cloud).
            min_circularity: Minimum circularity (4π × area / perimeter²).
            min_solidity: Minimum solidity (area / convex hull area).
            min_contrast: Minimum average edge gradient strength.
            min_edge_steepness: Minimum edge steepness (brightness difference
                                between inside and outside of contour).
                                Higher = only sharp edges (close objects).
                                Lower = allows gradual edges (distant clouds).
                                Birds typically 15+, clouds typically <8.
            canny_low: Canny edge detection lower threshold.
            canny_high: Canny edge detection upper threshold.
            blur_size: Gaussian blur kernel size before edge detection.
            dilate_iterations: Dilate edges to help close small gaps.
            close_gaps: Apply morphological closing to connect nearby edges.
            close_kernel_size: Kernel size for gap closing.
        """
        self.min_area = min_area
        self.max_area = max_area
        self.min_circularity = min_circularity
        self.min_solidity = min_solidity
        self.min_contrast = min_contrast
        self.min_edge_steepness = min_edge_steepness
        self.canny_low = canny_low
        self.canny_high = canny_high
        self.blur_size = blur_size
        self.dilate_iterations = dilate_iterations
        self.close_gaps = close_gaps
        self.close_kernel_size = close_kernel_size

    def detect(self, frame: np.ndarray) -> list[ContrastObject]:
        """
        Detect closed-loop contrast objects in the frame.

        Args:
            frame: BGR video frame.

        Returns:
            List of ContrastObject instances.
        """
        # Convert to grayscale
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Light blur to reduce noise but preserve edges
        if self.blur_size > 1:
            gray = cv2.GaussianBlur(gray, (self.blur_size, self.blur_size), 0)

        # Compute gradient magnitude for contrast strength measurement
        grad_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        grad_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
        gradient_mag = np.sqrt(grad_x ** 2 + grad_y ** 2).astype(np.uint8)

        # Canny edge detection — finds contrast boundaries
        edges = cv2.Canny(gray, self.canny_low, self.canny_high)

        # Dilate edges slightly to help close tiny gaps in contours
        if self.dilate_iterations > 0:
            kernel_d = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
            edges = cv2.dilate(edges, kernel_d, iterations=self.dilate_iterations)

        # Morphological closing to bridge small gaps and form closed loops
        if self.close_gaps:
            kernel_c = cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE,
                (self.close_kernel_size, self.close_kernel_size),
            )
            edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel_c)

        # Find contours — RETR_EXTERNAL gets only outer contours (closed loops)
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        objects = []
        for contour in contours:
            area = cv2.contourArea(contour)

            # Size filter
            if area < self.min_area or area > self.max_area:
                continue

            perimeter = cv2.arcLength(contour, closed=True)
            if perimeter == 0:
                continue

            # Circularity: 4π × area / perimeter²
            # Perfect circle = 1.0, line = 0.0
            # Birds/drones are irregular but still closed shapes (~0.2-0.7)
            # Cloud edges are open/wispy (~0.0-0.1)
            circularity = (4 * np.pi * area) / (perimeter ** 2)

            if circularity < self.min_circularity:
                continue

            # Solidity: area / convex hull area
            # Solid objects score high, wispy/fragmented edges score low
            hull = cv2.convexHull(contour)
            hull_area = cv2.contourArea(hull)
            solidity = area / hull_area if hull_area > 0 else 0

            if solidity < self.min_solidity:
                continue

            # Contrast strength: average gradient magnitude along the contour
            # Strong edges = real object boundary, weak edges = gradual cloud transition
            mask = np.zeros(gray.shape, dtype=np.uint8)
            cv2.drawContours(mask, [contour], -1, 255, 2)
            contrast_strength = cv2.mean(gradient_mag, mask=mask)[0]

            if contrast_strength < self.min_contrast:
                continue

            # Compute bounding box and center
            x, y, w, h = cv2.boundingRect(contour)
            M = cv2.moments(contour)
            if M["m00"] > 0:
                cx = int(M["m10"] / M["m00"])
                cy = int(M["m01"] / M["m00"])
            else:
                cx = x + w // 2
                cy = y + h // 2

            # EDGE STEEPNESS: measure how sharp the boundary is
            # Compare brightness just inside vs just outside the contour
            # Sharp objects (birds): big difference over few pixels → high steepness
            # Gradual edges (clouds): small difference over many pixels → low steepness
            frame_h, frame_w = gray.shape

            # Create inside mask (erode contour inward by 2px)
            inside_mask = np.zeros(gray.shape, dtype=np.uint8)
            cv2.drawContours(inside_mask, [contour], -1, 255, -1)  # filled
            erode_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
            inside_eroded = cv2.erode(inside_mask, erode_kernel, iterations=1)

            # Create outside mask (dilate contour outward by 2px, minus the inside)
            outside_dilated = cv2.dilate(inside_mask, erode_kernel, iterations=1)
            outside_mask = cv2.subtract(outside_dilated, inside_mask)

            # Get brightness of inside and outside bands
            inside_pixels = gray[inside_eroded > 0]
            outside_pixels = gray[outside_mask > 0]

            if len(inside_pixels) > 0 and len(outside_pixels) > 0:
                inside_brightness = np.mean(inside_pixels)
                outside_brightness = np.mean(outside_pixels)
                edge_steepness = abs(outside_brightness - inside_brightness)
            else:
                edge_steepness = 0.0

            if edge_steepness < self.min_edge_steepness:
                continue  # too gradual — likely a cloud edge

            obj = ContrastObject(
                bbox=(x, y, x + w, y + h),
                area=area,
                perimeter=perimeter,
                center=(cx, cy),
                circularity=circularity,
                solidity=solidity,
                contrast_strength=contrast_strength,
                edge_steepness=edge_steepness,
                contour=contour,
            )
            objects.append(obj)

        # Sort by contrast strength (strongest first)
        objects.sort(key=lambda o: o.contrast_strength, reverse=True)
        return objects

    def get_edge_mask(self, frame: np.ndarray) -> np.ndarray:
        """Get the raw edge mask for visualization."""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if self.blur_size > 1:
            gray = cv2.GaussianBlur(gray, (self.blur_size, self.blur_size), 0)

        edges = cv2.Canny(gray, self.canny_low, self.canny_high)

        if self.dilate_iterations > 0:
            kernel_d = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
            edges = cv2.dilate(edges, kernel_d, iterations=self.dilate_iterations)

        if self.close_gaps:
            kernel_c = cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE,
                (self.close_kernel_size, self.close_kernel_size),
            )
            edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel_c)

        return edges
