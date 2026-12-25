"""Annotation helpers: boxes/contours with labels, flight paths, and a stats panel."""

import time

import cv2
import numpy as np

FONT = cv2.FONT_HERSHEY_SIMPLEX

# BGR
COLORS = {
    "drone": (40, 40, 255),
    "bird": (80, 220, 80),
    "airplane/jet": (255, 160, 40),
    "kite": (255, 80, 200),
    None: (0, 200, 255),        # unlabelled object
}
TRACK_COLOR = (0, 255, 255)


def _color(det):
    if det.label is None and det.source == "track":
        return TRACK_COLOR
    return COLORS.get(det.label, (200, 200, 200) if det.label else COLORS[None])


def _label_text(det):
    tag = f"#{det.track_id} " if det.track_id is not None else ""
    if det.label:
        return f"{tag}{det.label.upper()} {det.label_conf:.0%}"
    if det.source == "track":
        return f"{tag}SMALL"
    return f"{tag}OBJECT {det.score:.0%}"


def draw_detections(frame: np.ndarray, detections, debug: bool = False, labels: bool = True) -> np.ndarray:
    out = frame.copy()
    scale = max(0.4, frame.shape[1] / 2000)
    thick = max(1, round(frame.shape[1] / 700))
    for d in detections:
        color = _color(d)
        x1, y1, x2, y2 = d.bbox
        if d.contour is not None and d.source != "yolo":
            cv2.drawContours(out, [d.contour], -1, color, thick)
        # Small targets get a box with margin so they're visible in a GIF.
        m = 6 if (x2 - x1) < 30 else 0
        cv2.rectangle(out, (x1 - m, y1 - m), (x2 + m, y2 + m), color, thick)

        if not labels:
            continue
        text = _label_text(d)
        (tw, th), _ = cv2.getTextSize(text, FONT, scale, thick)
        ty = max(y1 - m - 6, th + 4)
        cv2.rectangle(out, (x1 - m, ty - th - 4), (x1 - m + tw + 4, ty + 4), color, -1)
        cv2.putText(out, text, (x1 - m + 2, ty), FONT, scale, (0, 0, 0), thick, cv2.LINE_AA)
        if debug:
            cv2.putText(out, f"{d.source} area:{(x2 - x1) * (y2 - y1)}", (x1, y2 + m + 14),
                        FONT, scale * 0.8, color, 1, cv2.LINE_AA)
    return out


def draw_paths(frame: np.ndarray, tracks) -> np.ndarray:
    """Draw where each track has been, in place, brighter towards the present."""
    thick = max(1, round(frame.shape[1] / 900))
    for t in tracks:
        color = np.array(COLORS.get(t.label, COLORS[None]), float)
        pts = np.round(np.array(t.path) * 16).astype(int)
        for i in range(1, len(pts)):
            shade = 0.35 + 0.65 * i / len(pts)
            cv2.line(frame, tuple(map(int, pts[i - 1])), tuple(map(int, pts[i])),
                     tuple(color * shade), thick, cv2.LINE_AA, 4)
    return frame


def draw_panel(frame: np.ndarray, lines: list[str]) -> np.ndarray:
    """Semi-transparent stats panel in the top-left corner."""
    scale = max(0.45, frame.shape[1] / 2000)
    step = int(26 * scale / 0.5)
    width = max(cv2.getTextSize(l, FONT, scale, 1)[0][0] for l in lines) + 20
    roi = frame[5:15 + step * len(lines), 5:5 + width]
    roi[:] = (roi * 0.4).astype(np.uint8)
    for i, line in enumerate(lines):
        cv2.putText(frame, line, (12, 5 + step * (i + 1) - 4), FONT, scale, (0, 255, 0), 1, cv2.LINE_AA)
    return frame


def overlay_mask(frame: np.ndarray, mask: np.ndarray, color=(0, 255, 0)) -> np.ndarray:
    """Tint mask pixels, for the motion/edge debug views."""
    if mask is None:
        return frame
    tint = np.zeros_like(frame)
    tint[mask > 0] = color
    return cv2.addWeighted(frame, 1.0, tint, 0.4, 0)


def timestamp() -> str:
    return time.strftime("%H:%M:%S")
