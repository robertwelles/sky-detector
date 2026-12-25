"""
Camera motion and viewing geometry.

CameraMotion works out how the whole picture shifted, turned or zoomed since the
last frame, from the background itself: corner features tracked with optical flow
and fitted with RANSAC, or a whole-image least-squares fit when the sky is too soft for corners.
Motion detection and tracking use it to tell "the bird moved" from "the camera moved".

CameraView turns pixels into angles, and angles into a rough distance.
"""

import math
from collections import deque

import cv2
import numpy as np

IDENTITY = np.float64([[1, 0, 0], [0, 1, 0]])


def compose(later: np.ndarray, earlier: np.ndarray) -> np.ndarray:
    """The 2x3 transform that applies `earlier`, then `later`."""
    return (np.vstack([later, [0, 0, 1]]) @ np.vstack([earlier, [0, 0, 1]]))[:2]


def apply_to_points(m: np.ndarray, pts) -> np.ndarray:
    return np.asarray(pts, np.float64).reshape(-1, 2) @ m[:, :2].T + m[:, 2]


class CameraMotion:
    MIN_INLIERS = 12
    MIN_CLOUD_TEXTURE = 0.002     # variance of the blurred sky's slope in its flattest direction

    def __init__(self, width: int = 480, start_speed: float = 0.3, stop_speed: float = 0.15,
                 settle_frames: int = 30):
        """
        Args:
            width: Frames are analysed at this width. Smaller is faster.
            start_speed: Background speed (px/frame) that counts as a moving camera.
            stop_speed: The camera is still once it stays below this...
            settle_frames: ...for this many frames.
        """
        self.width = width
        self.start_speed = start_speed
        self.stop_speed = stop_speed
        self.settle_frames = settle_frames
        self.reset()

    def reset(self):
        self.prev = None
        self.speeds = deque(maxlen=self.settle_frames)
        self.moving = False
        self.reliable = False     # False when the background gave no usable match
        self.transform = IDENTITY.copy()
        self.shift = np.zeros(2)  # last known background movement, px/frame

    def update(self, gray: np.ndarray, ignore=()) -> np.ndarray:
        """
        Return the 2x3 transform from the previous frame's pixels to this frame's.

        ignore: boxes (in the previous frame) of flying objects, which would
        otherwise be the sharpest features in an empty sky.
        """
        h, w = gray.shape
        scale = min(1.0, self.width / w)
        small = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        small = cv2.GaussianBlur(small, (5, 5), 0)
        prev, self.prev = self.prev, small
        if prev is None or prev.shape != small.shape:
            self.transform, self.reliable = IDENTITY.copy(), False
            return self.transform

        m = self._from_features(prev, small, ignore, scale)
        if m is None:
            m = self._from_clouds(prev, small, ignore, scale)
        self.reliable = m is not None
        if m is None:
            m = IDENTITY.copy()
        m[:, 2] /= scale
        if self.reliable:
            self.shift = (apply_to_points(m, [w / 2, h / 2])[0] - [w / 2, h / 2])
        self.transform = m

        # Average shift of the four corners and the centre.
        pts = np.float64([[0, 0], [w, 0], [0, h], [w, h], [w / 2, h / 2]])
        self.speeds.append(float(np.linalg.norm(apply_to_points(m, pts) - pts, axis=1).mean()))
        recent = list(self.speeds)
        if not self.moving:
            self.moving = len(recent) >= 5 and float(np.median(recent[-5:])) > self.start_speed
        elif len(recent) == self.settle_frames and float(np.median(recent)) < self.stop_speed:
            self.moving = False
        return m

    def _from_features(self, prev, cur, ignore, scale):
        mask = np.full(prev.shape, 255, np.uint8)
        for x1, y1, x2, y2 in ignore:
            a = int(x1 * scale) - 4, int(y1 * scale) - 4
            cv2.rectangle(mask, a, (int(x2 * scale) + 4, int(y2 * scale) + 4), 0, -1)
        p0 = cv2.goodFeaturesToTrack(prev, 250, 0.01, 8, mask=mask)
        if p0 is None or len(p0) < self.MIN_INLIERS:
            return None
        lk = dict(winSize=(21, 21), maxLevel=3)
        p1, ok1, _ = cv2.calcOpticalFlowPyrLK(prev, cur, p0, None, **lk)
        back, ok2, _ = cv2.calcOpticalFlowPyrLK(cur, prev, p1, None, **lk)
        # Keep points that land back where they started when tracked in reverse.
        err = np.abs(p0 - back).reshape(-1, 2).max(axis=1)
        good = (ok1.ravel() == 1) & (ok2.ravel() == 1) & (err < 0.5)
        if good.sum() < self.MIN_INLIERS:
            return None
        m, inliers = cv2.estimateAffinePartial2D(p0[good], p1[good], method=cv2.RANSAC,
                                                 ransacReprojThreshold=1.0)
        if m is None or inliers.sum() < max(self.MIN_INLIERS, 0.4 * good.sum()):
            return None
        if not 0.85 < math.hypot(m[0, 0], m[1, 0]) < 1.18:
            return None
        return m

    def _from_clouds(self, prev, cur, ignore, scale):
        """Shift that best lines up two soft images, or None if the sky is featureless."""
        # Blurring this hard removes sensor noise, which stays put when the camera moves.
        a, b = (cv2.GaussianBlur(cv2.resize(i, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
                                 .astype(np.float32), (0, 0), 3) for i in (prev, cur))
        k = scale / 2
        mask = np.full(a.shape, 255, np.uint8)
        dx, dy = self.shift * k
        for x1, y1, x2, y2 in ignore:
            # Hide each object at its old place and at its likely new one.
            for ox, oy in ((0, 0), (dx, dy)):
                cv2.rectangle(mask, (int(x1 * k + ox) - 8, int(y1 * k + oy) - 8),
                              (int(x2 * k + ox) + 8, int(y2 * k + oy) + 8), 0, -1)
        # Gauss-Newton: the shift (and overall brightness change) that best explains
        # the difference between the two images, ignoring pixels that fit badly.
        gx, gy = np.gradient(a, axis=1), np.gradient(a, axis=0)
        h, w = a.shape
        use = mask > 0
        if use.sum() < 0.3 * use.size:
            return None
        if np.linalg.eigvalsh(np.cov(gx[use], gy[use]))[0] < self.MIN_CLOUD_TEXTURE:
            return None
        for _ in range(8):
            m = np.float64([[1, 0, dx], [0, 1, dy]])
            old, sx, sy = (cv2.warpAffine(i, m, (w, h), borderValue=float("nan")) for i in (a, gx, gy))
            error = b - old
            ok = use & np.isfinite(error) & np.isfinite(sx) & np.isfinite(sy)
            if ok.sum() < 0.3 * ok.size:
                return None
            offset = np.median(error[ok])
            spread = np.median(np.abs(error[ok] - offset)) + 1e-3
            ok &= np.abs(error - offset) < 4 * spread
            columns = np.column_stack([-sx[ok], -sy[ok], np.ones(ok.sum(), np.float32)]).astype(np.float64)
            step = np.linalg.lstsq(columns.T @ columns, columns.T @ error[ok], rcond=None)[0]
            dx, dy = dx + step[0], dy + step[1]
            if math.hypot(step[0], step[1]) < 0.01:
                break
        else:
            return None              # did not settle
        dx, dy = dx * 2, dy * 2      # in pixels of the `width`-wide image
        if math.hypot(dx, dy) > 0.2 * prev.shape[1]:
            return None
        return np.float64([[1, 0, dx], [0, 1, dy]])


class CameraView:
    """Pixels to angles, for a camera with a known horizontal field of view."""

    def __init__(self, hfov: float, heading: float | None = None, elevation: float = 0.0):
        """
        Args:
            hfov: Horizontal field of view in degrees.
            heading: Compass direction the camera points at. None = bearings are
                relative to the centre of the picture.
            elevation: How far above the horizon the camera points, in degrees.
        """
        if not 0 < hfov < 180:
            raise ValueError("hfov must be between 0 and 180 degrees")
        self.hfov = hfov
        self.heading = heading
        self.elevation = elevation

    def focal_px(self, frame_width: int) -> float:
        return frame_width / 2 / math.tan(math.radians(self.hfov) / 2)

    def direction(self, point, frame_shape) -> tuple[float, float]:
        """(bearing, elevation) in degrees of a pixel."""
        h, w = frame_shape[:2]
        f = self.focal_px(w)
        right, up = point[0] - w / 2, h / 2 - point[1]
        e = math.radians(self.elevation)
        forward, up = f * math.cos(e) - up * math.sin(e), f * math.sin(e) + up * math.cos(e)
        bearing = math.degrees(math.atan2(right, forward))
        if self.heading is not None:
            bearing = (bearing + self.heading) % 360
        return bearing, math.degrees(math.atan2(up, math.hypot(right, forward)))

    def distance(self, size_px: float, real_size: float, frame_width: int) -> float:
        """Distance in the unit of real_size to something size_px pixels across."""
        return real_size * self.focal_px(frame_width) / size_px


def apparent_size(gray: np.ndarray, bbox: tuple) -> float | None:
    """
    Longest dimension in pixels of the object inside bbox.

    Detection boxes are padded by blurring and dilation, which would make a
    10-pixel bird look twice as close. So this measures the pixels that differ from
    the surrounding sky by at least half of the object's peak contrast.
    """
    x1, y1, x2, y2 = (int(v) for v in bbox)
    pad = 6
    crop = gray[max(0, y1 - pad):y2 + pad, max(0, x1 - pad):x2 + pad]
    if min(crop.shape) < 5:
        return None
    border = np.concatenate([crop[:2].ravel(), crop[-2:].ravel(), crop[:, :2].ravel(), crop[:, -2:].ravel()])
    diff = np.abs(crop.astype(np.float32) - float(np.median(border)))
    peak = float(diff.max())
    if peak < 10:
        return None
    n, labels = cv2.connectedComponents((diff >= peak / 2).astype(np.uint8), connectivity=8)
    blob = labels == labels[np.unravel_index(int(diff.argmax()), diff.shape)]
    ys, xs = np.nonzero(blob)
    (_, (rw, rh), _) = cv2.minAreaRect(np.column_stack([xs, ys]).astype(np.float32))
    return max(rw, rh) + 1
