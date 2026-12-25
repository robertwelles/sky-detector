"""
Alerts: one event per object, once it is clear what it is.

An event is raised when a confirmed track has kept the same label over several
classifier looks (or, for "any", has actually travelled across the sky). Each event is
appended to events.jsonl with a snapshot, and can be posted to a webhook as JSON.
"""

import json
import threading
import time
import urllib.request
from pathlib import Path

import cv2

MIN_LOOKS = 3           # classifier results that must agree
MIN_SIGHTINGS = 15      # "any": frames seen...
MIN_TRAVEL = 2.0        # ...and distance covered, in multiples of the object's box


class Alerter:
    def __init__(self, labels, out_dir="alerts", min_confidence: float = 0.4,
                 webhook: str | None = None):
        """
        Args:
            labels: Labels to alert on, e.g. ["drone"], or ["any"] for every moving object.
            out_dir: Folder for events.jsonl and snapshots.
            min_confidence: Lowest track-level confidence that raises an alert.
            webhook: URL that receives each event as a JSON POST.
        """
        self.labels = set(labels)
        self.out_dir = Path(out_dir)
        self.min_confidence = min_confidence
        self.webhook = webhook
        self.alerted: set[int] = set()

    def _is_due(self, t) -> bool:
        if t.id in self.alerted or not t.confirmed or t.misses:
            return False
        # Labels can carry a longer display name, such as airplane/jet.
        if t.label and {t.label, t.label.split("/")[0]} & self.labels:
            return t.vote_counts[t.label] >= MIN_LOOKS and t.label_conf >= self.min_confidence
        return "any" in self.labels and t.hits >= MIN_SIGHTINGS and t.displacement > MIN_TRAVEL * t.extent

    def update(self, tracks, frame, info=None) -> list[dict]:
        """
        Check this frame's tracks. info(track) may return extra fields for the event,
        such as time, bearing and distance. Returns the new events.
        """
        events = []
        for t in tracks:
            if not self._is_due(t):
                continue
            self.alerted.add(t.id)
            event = {"track": t.id, "label": t.label, "confidence": round(t.label_conf, 3),
                     "bbox": [int(v) for v in t.bbox],
                     "wall_time": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
            event.update(info(t) if info else {})
            event["snapshot"] = self._snapshot(t, frame)
            with open(self.out_dir / "events.jsonl", "a") as f:
                f.write(json.dumps(event) + "\n")
            if self.webhook:
                # In the background, so a slow server doesn't stall the video.
                threading.Thread(target=self._post, args=(event,)).start()
            events.append(event)
        return events

    def _snapshot(self, t, frame) -> str:
        self.out_dir.mkdir(parents=True, exist_ok=True)
        x1, y1, x2, y2 = t.bbox
        pad = max(40, int(t.extent))
        crop = frame[max(0, y1 - pad):y2 + pad, max(0, x1 - pad):x2 + pad]
        scale = max(1, round(320 / max(crop.shape[:2])))
        crop = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        # Track IDs restart every run, so the time keeps names unique.
        name = f"{time.strftime('%Y%m%d-%H%M%S')}_{t.label or 'object'}_{t.id}.jpg".replace("/", "-")
        cv2.imwrite(str(self.out_dir / name), crop)
        return name

    def _post(self, event):
        request = urllib.request.Request(self.webhook, json.dumps(event).encode(),
                                         {"Content-Type": "application/json"})
        try:
            urllib.request.urlopen(request, timeout=10).close()
        except (OSError, ValueError) as e:
            print(f"  webhook failed: {e}")
