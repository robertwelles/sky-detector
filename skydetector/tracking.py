"""
Persistence tracking.

Far-away objects are too small for the contrast check, so the hybrid pipeline
trusts a bare motion region only once it has shown up in roughly the same place
for several frames in a row. Cloud flicker rarely lasts more than one or two.
"""

import math


class PersistenceTracker:
    def __init__(self, persist_frames: int = 3, match_distance: float = 60, expire_frames: int = 5):
        """
        Args:
            persist_frames: Consecutive sightings needed before a track is confirmed.
            match_distance: Max centre-to-centre jump (px) between frames for the same object.
            expire_frames: Drop a track after this many frames without a match.
        """
        self.persist_frames = persist_frames
        self.match_distance = match_distance
        self.expire_frames = expire_frames
        self.tracks: dict[int, dict] = {}
        self.next_id = 0
        self.frame = 0

    def update(self, detections: list[tuple]) -> list[tuple]:
        """
        detections: [(bbox, center), ...] for this frame.
        Returns [(bbox, center, track_id), ...] for confirmed tracks seen this frame.
        """
        self.frame += 1
        taken = set()
        for bbox, center in detections:
            best, best_d = None, self.match_distance
            for tid, t in self.tracks.items():
                if tid in taken:
                    continue
                d = math.dist(center, t["center"])
                if d < best_d:
                    best, best_d = tid, d
            if best is None:
                best = self.next_id
                self.next_id += 1
                self.tracks[best] = {"count": 0}
            self.tracks[best].update(center=center, bbox=bbox, last_seen=self.frame)
            self.tracks[best]["count"] += 1
            taken.add(best)

        for tid in [t for t, v in self.tracks.items() if self.frame - v["last_seen"] > self.expire_frames]:
            del self.tracks[tid]

        return [
            (t["bbox"], t["center"], tid)
            for tid, t in self.tracks.items()
            if t["count"] >= self.persist_frames and t["last_seen"] == self.frame
        ]
