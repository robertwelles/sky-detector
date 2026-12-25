"""
Tracking: give every object an ID and a flight path.

Each track is a constant-velocity Kalman filter. A detection joins the track whose
predicted position it is closest to, so IDs survive a few missed frames and birds
passing near each other. When the camera moves, tracks are carried along with the
background first, so speeds and paths are relative to the sky, not to the picture.

A track is confirmed after it has been seen in several frames, which is also how
hybrid mode decides to trust motion regions that are too small for the contrast test.
"""

import math
from collections import deque

import numpy as np

from .camera import apply_to_points

PATH_LENGTH = 90


class Track:
    MEASUREMENT_VAR = 4.0      # px^2, jitter of a detection's centre
    ACCEL_VAR = 1.0            # (px/frame^2)^2, how hard objects may turn

    def __init__(self, track_id: int, bbox: tuple, center: tuple, frame: int, max_speed: float):
        self.id = track_id
        self.bbox = bbox
        self.pos = np.float64(center)
        self.vel = np.zeros(2)
        self.cov = np.diag([self.MEASUREMENT_VAR, (max_speed / 3) ** 2])   # same for x and y
        self.first_frame = self.last_frame = frame
        self.hits = 1
        self.misses = 0
        self.confirmed = False
        self.path = deque([self.pos.copy()], maxlen=PATH_LENGTH)   # in current-frame pixels
        self.start = self.pos.copy()
        self.sizes: deque = deque(maxlen=PATH_LENGTH)
        self.votes: dict[str, float] = {}
        self.vote_counts: dict[str, int] = {}
        self.classified = 0              # times the classifier looked at this track
        self.last_classified = -1

    # --- motion ------------------------------------------------------------

    def move_with_camera(self, m: np.ndarray):
        self.pos = apply_to_points(m, self.pos)[0]
        self.start = apply_to_points(m, self.start)[0]
        self.vel = m[:, :2] @ self.vel
        self.path = deque(apply_to_points(m, self.path), maxlen=PATH_LENGTH)

    def predict(self):
        f = np.float64([[1, 1], [0, 1]])
        q = self.ACCEL_VAR * np.float64([[0.25, 0.5], [0.5, 1]])
        self.pos = self.pos + self.vel
        self.cov = f @ self.cov @ f.T + q

    @property
    def gate(self) -> float:
        """How far (px) from the prediction a detection may be."""
        return 3 * math.sqrt(self.cov[0, 0] + self.MEASUREMENT_VAR) + 0.5 * self.extent

    @property
    def extent(self) -> float:
        return max(self.bbox[2] - self.bbox[0], self.bbox[3] - self.bbox[1])

    def correct(self, bbox, center, frame):
        gain = self.cov[:, 0] / (self.cov[0, 0] + self.MEASUREMENT_VAR)
        residual = np.float64(center) - self.pos
        self.pos = self.pos + gain[0] * residual
        self.vel = self.vel + gain[1] * residual
        self.cov = self.cov - np.outer(gain, self.cov[0])
        self.bbox = bbox
        self.last_frame = frame
        self.hits += 1
        self.misses = 0
        self.path.append(self.pos.copy())

    # --- summary -----------------------------------------------------------

    @property
    def speed(self) -> float:
        """Pixels per processed frame, relative to the background."""
        return float(np.linalg.norm(self.vel))

    @property
    def displacement(self) -> float:
        """Straight-line pixels from where the track started. A swaying branch stays near 0."""
        return float(np.linalg.norm(self.pos - self.start))

    @property
    def size(self) -> float | None:
        """Apparent size in pixels. A high percentile, because a wingspan is often seen edge-on."""
        return float(np.percentile(self.sizes, 80)) if self.sizes else None

    # --- label -------------------------------------------------------------

    def vote(self, label: str | None, confidence: float = 0.0):
        """Record one classifier result; None means it saw nothing it knows."""
        self.classified += 1
        if label is not None:
            self.votes[label] = self.votes.get(label, 0.0) + confidence
            self.vote_counts[label] = self.vote_counts.get(label, 0) + 1

    @property
    def label(self) -> str | None:
        return max(self.votes, key=self.votes.get) if self.votes else None

    @property
    def label_conf(self) -> float:
        """Mean confidence over every look, counting looks that said something else as 0."""
        return self.votes[self.label] / self.classified if self.votes else 0.0


class Tracker:
    def __init__(self, confirm_frames: int = 3, max_misses: int = 12, max_speed: float = 45):
        """
        Args:
            confirm_frames: Sightings needed before a track is confirmed.
            max_misses: Drop a confirmed track after this many frames unseen.
                Unconfirmed ones go after two.
            max_speed: Fastest expected object, px per frame.
        """
        self.confirm_frames = confirm_frames
        self.max_misses = max_misses
        self.max_speed = max_speed
        self.tracks: list[Track] = []
        self.next_id = 1
        self.frame = 0

    @property
    def confirmed(self) -> list[Track]:
        return [t for t in self.tracks if t.confirmed]

    def update(self, detections: list[tuple], camera: np.ndarray | None = None) -> list[Track]:
        """
        detections: [(bbox, center), ...] for this frame.
        camera: transform from the previous frame to this one (see CameraMotion).
        Returns the track of each detection, in the same order.
        """
        self.frame += 1
        for t in self.tracks:
            if camera is not None:
                t.move_with_camera(camera)
            t.predict()

        # Closest pairs first, relative to how uncertain each prediction is.
        pairs = []
        for ti, t in enumerate(self.tracks):
            gate = t.gate
            for di, (_, center) in enumerate(detections):
                d = math.dist(center, t.pos)
                if d < gate:
                    # Prefer established tracks over ones that just appeared.
                    pairs.append((d / gate + (0 if t.confirmed else 0.5), ti, di))
        pairs.sort()
        assigned: dict[int, Track] = {}
        used = set()
        for _, ti, di in pairs:
            if ti in used or di in assigned:
                continue
            used.add(ti)
            assigned[di] = self.tracks[ti]
            self.tracks[ti].correct(*detections[di], self.frame)

        for ti, t in enumerate(self.tracks):
            if ti not in used:
                t.misses += 1
        for di, (bbox, center) in enumerate(detections):
            if di not in assigned:
                assigned[di] = Track(self.next_id, bbox, center, self.frame, self.max_speed)
                self.next_id += 1
                self.tracks.append(assigned[di])

        for t in self.tracks:
            t.confirmed = t.confirmed or t.hits >= self.confirm_frames
        self.tracks = [t for t in self.tracks if t.misses <= (self.max_misses if t.confirmed else 2)]
        return [assigned[i] for i in range(len(detections))]
