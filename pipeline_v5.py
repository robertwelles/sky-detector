"""
Sky Detector - Pipeline v5 (Combined Contrast + Motion)
Close/medium range: Contrast detection (closed-loop edges)
Far range: Motion detection (anything moving, must persist across frames)

A detection counts if:
  - Contrast detector finds it (trusted immediately), OR
  - Motion detector finds it AND it persists for N consecutive frames
    (filters out cloud flickers that only last 1-2 frames)

Usage:
    python pipeline_v5.py --source video.mp4
    python pipeline_v5.py --source video.mp4 --classify
    python pipeline_v5.py --source video.mp4 --persist-frames 5

Controls:
    q       - Quit
    e       - Toggle edge mask overlay
    m       - Toggle motion mask overlay
    d       - Toggle debug info
    c       - Toggle YOLO classification
    s       - Screenshot
    SPACE   - Pause/resume
    +/-     - Adjust contrast sensitivity
"""

import argparse
import time
from collections import defaultdict

import cv2
import numpy as np

from contrast_detector import ContrastDetector
from motion import MotionDetector
from detector import SkyDetector


class PersistenceTracker:
    """
    Tracks motion detections across frames.
    Only promotes a detection to "confirmed" if it persists
    for N consecutive frames in roughly the same location.
    """

    def __init__(self, persist_frames: int = 3, match_distance: int = 60, expire_frames: int = 5):
        """
        Args:
            persist_frames: How many consecutive frames a detection must appear
                            before it's considered real.
            match_distance: Max pixel distance to consider two detections in
                            consecutive frames as the same object.
            expire_frames: Remove tracked objects after this many frames without a match.
        """
        self.persist_frames = persist_frames
        self.match_distance = match_distance
        self.expire_frames = expire_frames

        # tracked_objects: dict of id -> {center, count, last_seen, bbox}
        self.tracked = {}
        self.next_id = 0
        self.frame_number = 0

    def update(self, detections: list) -> list:
        """
        Update tracker with new detections.

        Args:
            detections: List of (bbox, center) tuples from motion detector.

        Returns:
            List of (bbox, center, track_id) tuples for confirmed persistent objects.
        """
        self.frame_number += 1

        # Match new detections to existing tracked objects
        matched_ids = set()
        unmatched_detections = []

        for bbox, center in detections:
            best_id = None
            best_dist = float('inf')

            for tid, track in self.tracked.items():
                dist = np.sqrt(
                    (center[0] - track["center"][0]) ** 2 +
                    (center[1] - track["center"][1]) ** 2
                )
                if dist < self.match_distance and dist < best_dist:
                    best_dist = dist
                    best_id = tid

            if best_id is not None and best_id not in matched_ids:
                # Update existing track
                self.tracked[best_id]["center"] = center
                self.tracked[best_id]["bbox"] = bbox
                self.tracked[best_id]["count"] += 1
                self.tracked[best_id]["last_seen"] = self.frame_number
                matched_ids.add(best_id)
            else:
                unmatched_detections.append((bbox, center))

        # Create new tracks for unmatched detections
        for bbox, center in unmatched_detections:
            self.tracked[self.next_id] = {
                "center": center,
                "bbox": bbox,
                "count": 1,
                "last_seen": self.frame_number,
            }
            self.next_id += 1

        # Expire old tracks
        expired = [
            tid for tid, track in self.tracked.items()
            if self.frame_number - track["last_seen"] > self.expire_frames
        ]
        for tid in expired:
            del self.tracked[tid]

        # Return confirmed persistent detections
        confirmed = []
        for tid, track in self.tracked.items():
            if track["count"] >= self.persist_frames and track["last_seen"] == self.frame_number:
                confirmed.append((track["bbox"], track["center"], tid))

        return confirmed


def draw_results(frame, contrast_objects, motion_confirmed, classifications=None, show_debug=False):
    """Draw all detections on the frame."""
    annotated = frame.copy()
    font = cv2.FONT_HERSHEY_SIMPLEX

    # Draw contrast detections (green — trusted)
    for i, obj in enumerate(contrast_objects):
        x1, y1, x2, y2 = obj.bbox
        key = f"c_{i}"

        if classifications and key in classifications:
            label, conf = classifications[key]
            color = (0, 255, 0)
            text = f"{label.upper()} {conf:.0%}"
        else:
            color = (0, 255, 0)
            text = f"OBJECT ({obj.contrast_strength:.0f})"

        cv2.drawContours(annotated, [obj.contour], -1, color, 2)
        cv2.circle(annotated, obj.center, 3, color, -1)

        font_scale = 0.45
        (text_w, text_h), _ = cv2.getTextSize(text, font, font_scale, 2)
        label_y = max(y1 - 8, text_h + 5)
        cv2.rectangle(annotated, (x1, label_y - text_h - 4),
                       (x1 + text_w + 4, label_y + 4), color, -1)
        cv2.putText(annotated, text, (x1 + 2, label_y), font, font_scale, (0, 0, 0), 2)

        if show_debug:
            debug_lines = [
                f"[CONTRAST]",
                f"steep:{obj.edge_steepness:.1f}",
                f"circ:{obj.circularity:.2f}",
            ]
            for j, line in enumerate(debug_lines):
                cv2.putText(annotated, line, (x1, y2 + 14 + j * 14),
                           font, 0.35, color, 1)

    # Draw motion-confirmed detections (cyan — persistent motion)
    for i, (bbox, center, track_id) in enumerate(motion_confirmed):
        x1, y1, x2, y2 = bbox
        key = f"m_{i}"

        # Check if this overlaps with any contrast detection — skip if so
        overlaps = False
        for obj in contrast_objects:
            ox1, oy1, ox2, oy2 = obj.bbox
            # Simple overlap check
            if not (x2 < ox1 or x1 > ox2 or y2 < oy1 or y1 > oy2):
                overlaps = True
                break
        if overlaps:
            continue

        if classifications and key in classifications:
            label, conf = classifications[key]
            color = (255, 255, 0)  # cyan
            text = f"{label.upper()} {conf:.0%}"
        else:
            color = (255, 255, 0)  # cyan
            text = f"DISTANT #{track_id}"

        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
        cv2.circle(annotated, center, 3, color, -1)

        font_scale = 0.45
        (text_w, text_h), _ = cv2.getTextSize(text, font, font_scale, 2)
        label_y = max(y1 - 8, text_h + 5)
        cv2.rectangle(annotated, (x1, label_y - text_h - 4),
                       (x1 + text_w + 4, label_y + 4), color, -1)
        cv2.putText(annotated, text, (x1 + 2, label_y), font, font_scale, (0, 0, 0), 2)

        if show_debug:
            cv2.putText(annotated, "[MOTION-PERSIST]", (x1, y2 + 14),
                       font, 0.35, color, 1)

    return annotated


def draw_overlay(frame, contrast_count, motion_count, fps, canny_low, canny_high,
                  show_debug, classify_enabled, persist_frames):
    """Draw stats overlay."""
    lines = [
        f"FPS: {fps:.1f}",
        f"Contrast: {contrast_count}",
        f"Motion: {motion_count}",
        f"Canny: {canny_low}/{canny_high}",
        f"Persist: {persist_frames} frames",
        f"YOLO: {'ON' if classify_enabled else 'OFF'}",
        time.strftime("%H:%M:%S"),
    ]

    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.5
    y_offset = 22

    overlay = frame.copy()
    cv2.rectangle(overlay, (5, 5), (200, 15 + y_offset * len(lines)), (0, 0, 0), -1)
    frame = cv2.addWeighted(overlay, 0.6, frame, 0.4, 0)

    for i, line in enumerate(lines):
        cv2.putText(frame, line, (10, 22 + i * y_offset), font, font_scale, (0, 255, 0), 1)

    return frame


def main():
    parser = argparse.ArgumentParser(description="Sky Detector v5 - Combined Contrast + Motion")
    parser.add_argument("--source", default=0,
                        help="Camera index, video file, or RTSP URL")
    parser.add_argument("--classify", action="store_true",
                        help="Enable YOLO classification")
    parser.add_argument("--model", default="yolov8s.pt",
                        help="YOLO model (default: yolov8s.pt)")
    parser.add_argument("--confidence", type=float, default=0.2,
                        help="YOLO confidence threshold (default: 0.2)")

    # Contrast settings
    parser.add_argument("--canny-low", type=int, default=30,
                        help="Canny lower threshold (default: 30)")
    parser.add_argument("--canny-high", type=int, default=100,
                        help="Canny upper threshold (default: 100)")
    parser.add_argument("--min-area", type=int, default=15,
                        help="Min object area (default: 15)")
    parser.add_argument("--max-area", type=int, default=50000,
                        help="Max object area (default: 50000)")
    parser.add_argument("--min-circularity", type=float, default=0.15,
                        help="Min circularity (default: 0.15)")
    parser.add_argument("--min-solidity", type=float, default=0.3,
                        help="Min solidity (default: 0.3)")
    parser.add_argument("--min-contrast", type=float, default=15.0,
                        help="Min contrast strength (default: 15.0)")
    parser.add_argument("--min-steepness", type=float, default=5.0,
                        help="Min edge steepness (default: 5.0)")

    # Motion settings
    parser.add_argument("--motion-sensitivity", default="high",
                        choices=["low", "medium", "high", "ultra"],
                        help="Motion detection sensitivity (default: high)")
    parser.add_argument("--persist-frames", type=int, default=3,
                        help="Frames a motion detection must persist to be confirmed (default: 3)")
    parser.add_argument("--match-distance", type=int, default=60,
                        help="Max pixel distance to match detections across frames (default: 60)")

    # General
    parser.add_argument("--resize", type=int, default=960,
                        help="Resize frame width (default: 960)")
    parser.add_argument("--skip-frames", type=int, default=0,
                        help="Process every Nth frame (0 = all)")
    parser.add_argument("--show-edges", action="store_true",
                        help="Show edge overlay")
    parser.add_argument("--show-motion", action="store_true",
                        help="Show motion mask overlay")
    parser.add_argument("--show-debug", action="store_true",
                        help="Show debug info")
    parser.add_argument("--no-display", action="store_true",
                        help="Run headless")

    args = parser.parse_args()

    try:
        source = int(args.source)
    except (ValueError, TypeError):
        source = args.source

    canny_low = args.canny_low
    canny_high = args.canny_high

    SENSITIVITY_PRESETS = {
        "low": {"min_area": 500, "threshold": 40, "blur_size": 25},
        "medium": {"min_area": 150, "threshold": 25, "blur_size": 21},
        "high": {"min_area": 50, "threshold": 15, "blur_size": 15},
        "ultra": {"min_area": 20, "threshold": 10, "blur_size": 11},
    }
    sens = SENSITIVITY_PRESETS[args.motion_sensitivity]

    # Initialize contrast detector
    print(f"Contrast: canny {canny_low}/{canny_high}, steepness {args.min_steepness}")
    contrast_detector = ContrastDetector(
        min_area=args.min_area,
        max_area=args.max_area,
        min_circularity=args.min_circularity,
        min_solidity=args.min_solidity,
        min_contrast=args.min_contrast,
        min_edge_steepness=args.min_steepness,
        canny_low=canny_low,
        canny_high=canny_high,
    )

    # Initialize motion detector
    print(f"Motion: {args.motion_sensitivity}, persist {args.persist_frames} frames")
    motion_detector = MotionDetector(
        min_area=sens["min_area"],
        threshold=sens["threshold"],
        blur_size=sens["blur_size"],
        use_background_subtractor=True,
    )

    # Initialize persistence tracker
    tracker = PersistenceTracker(
        persist_frames=args.persist_frames,
        match_distance=args.match_distance,
    )

    # Initialize YOLO (optional)
    yolo_detector = None
    classify_enabled = args.classify
    if classify_enabled:
        print(f"Loading YOLO: {args.model}...")
        yolo_detector = SkyDetector(model_path=args.model, confidence_threshold=args.confidence)

    # Open video
    print(f"Opening: {source}")
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"Error: Could not open '{source}'.")
        return

    show_edges = args.show_edges
    show_motion = args.show_motion
    show_debug = args.show_debug
    paused = False
    frame_count = 0
    total_frames_read = 0
    fps = 0.0
    fps_start_time = time.time()
    screenshot_count = 0
    max_yolo_per_frame = 5

    print(f"\nSky Detector v5 — Contrast + Motion")
    print(f"Resize: {args.resize}px | Skip: {args.skip_frames}")
    print("Controls: [q] quit | [e] edges | [m] motion | [d] debug | [c] YOLO")
    print("          [s] screenshot | [SPACE] pause | [+/-] canny")
    print("-" * 55)

    try:
        while True:
            if not paused:
                ret, frame = cap.read()
                if not ret:
                    print("End of video.")
                    break

                total_frames_read += 1
                if args.skip_frames > 0 and total_frames_read % (args.skip_frames + 1) != 0:
                    continue

                # Resize
                orig_h, orig_w = frame.shape[:2]
                if orig_w > args.resize:
                    scale = args.resize / orig_w
                    frame = cv2.resize(frame, (args.resize, int(orig_h * scale)))

                # STAGE 1A: Contrast detection (close/medium range)
                contrast_objects = contrast_detector.detect(frame)

                # STAGE 1B: Motion detection (all ranges, especially far)
                motion_regions = motion_detector.detect(frame)

                # Feed motion detections into persistence tracker
                motion_inputs = [(r.bbox, r.center) for r in motion_regions]
                motion_confirmed = tracker.update(motion_inputs)

                # STAGE 2: YOLO classification (optional)
                classifications = {}
                if classify_enabled and yolo_detector:
                    frame_h, frame_w = frame.shape[:2]
                    yolo_count = 0

                    # Classify contrast detections
                    for i, obj in enumerate(contrast_objects):
                        if yolo_count >= max_yolo_per_frame:
                            break
                        x1, y1, x2, y2 = obj.bbox
                        w = x2 - x1
                        h_box = y2 - y1
                        pad = max(w, h_box, 40)
                        cx1, cy1 = max(0, x1 - pad), max(0, y1 - pad)
                        cx2, cy2 = min(frame_w, x2 + pad), min(frame_h, y2 + pad)
                        if cx2 - cx1 < 64:
                            extra = (64 - (cx2 - cx1)) // 2
                            cx1 = max(0, cx1 - extra)
                            cx2 = min(frame_w, cx2 + extra)
                        if cy2 - cy1 < 64:
                            extra = (64 - (cy2 - cy1)) // 2
                            cy1 = max(0, cy1 - extra)
                            cy2 = min(frame_h, cy2 + extra)
                        crop = frame[cy1:cy2, cx1:cx2]
                        if crop.size > 0:
                            dets = yolo_detector.detect(crop)
                            if dets:
                                classifications[f"c_{i}"] = (dets[0].label, dets[0].confidence)
                        yolo_count += 1

                    # Classify motion-confirmed detections
                    for i, (bbox, center, tid) in enumerate(motion_confirmed):
                        if yolo_count >= max_yolo_per_frame:
                            break
                        x1, y1, x2, y2 = bbox
                        w = x2 - x1
                        h_box = y2 - y1
                        pad = max(w, h_box, 40)
                        cx1, cy1 = max(0, x1 - pad), max(0, y1 - pad)
                        cx2, cy2 = min(frame_w, x2 + pad), min(frame_h, y2 + pad)
                        if cx2 - cx1 < 64:
                            extra = (64 - (cx2 - cx1)) // 2
                            cx1 = max(0, cx1 - extra)
                            cx2 = min(frame_w, cx2 + extra)
                        if cy2 - cy1 < 64:
                            extra = (64 - (cy2 - cy1)) // 2
                            cy1 = max(0, cy1 - extra)
                            cy2 = min(frame_h, cy2 + extra)
                        crop = frame[cy1:cy2, cx1:cx2]
                        if crop.size > 0:
                            dets = yolo_detector.detect(crop)
                            if dets:
                                classifications[f"m_{i}"] = (dets[0].label, dets[0].confidence)
                        yolo_count += 1

                # Draw
                annotated = draw_results(frame, contrast_objects, motion_confirmed,
                                          classifications, show_debug)
                annotated = draw_overlay(
                    annotated, len(contrast_objects), len(motion_confirmed),
                    fps, canny_low, canny_high, show_debug, classify_enabled,
                    args.persist_frames,
                )

                # Overlays
                if show_edges:
                    edge_mask = contrast_detector.get_edge_mask(frame)
                    edge_colored = cv2.cvtColor(edge_mask, cv2.COLOR_GRAY2BGR)
                    edge_colored[:, :, 0] = 0
                    edge_colored[:, :, 2] = 0
                    annotated = cv2.addWeighted(annotated, 0.7, edge_colored, 0.3, 0)

                if show_motion:
                    motion_mask = motion_detector.get_motion_mask(frame)
                    motion_colored = cv2.cvtColor(motion_mask, cv2.COLOR_GRAY2BGR)
                    motion_colored[:, :, 0] = 0
                    motion_colored[:, :, 1] = 0
                    annotated = cv2.addWeighted(annotated, 0.7, motion_colored, 0.3, 0)

                # FPS
                frame_count += 1
                elapsed = time.time() - fps_start_time
                if elapsed >= 1.0:
                    fps = frame_count / elapsed
                    frame_count = 0
                    fps_start_time = time.time()

                # Console output
                for i, obj in enumerate(contrast_objects):
                    key = f"c_{i}"
                    if key in classifications:
                        label, conf = classifications[key]
                        print(f"  [CONTRAST] {label} ({conf:.0%}) at {obj.center}")
                    else:
                        print(f"  [CONTRAST] object at {obj.center} steep={obj.edge_steepness:.1f}")

                for i, (bbox, center, tid) in enumerate(motion_confirmed):
                    key = f"m_{i}"
                    if key in classifications:
                        label, conf = classifications[key]
                        print(f"  [MOTION #{tid}] {label} ({conf:.0%}) at {center}")
                    else:
                        print(f"  [MOTION #{tid}] persistent object at {center}")

            if not args.no_display:
                cv2.imshow("Sky Detector v5", annotated)

                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                elif key == ord("e"):
                    show_edges = not show_edges
                    print(f"  Edges: {'ON' if show_edges else 'OFF'}")
                elif key == ord("m"):
                    show_motion = not show_motion
                    print(f"  Motion: {'ON' if show_motion else 'OFF'}")
                elif key == ord("d"):
                    show_debug = not show_debug
                    print(f"  Debug: {'ON' if show_debug else 'OFF'}")
                elif key == ord("c"):
                    classify_enabled = not classify_enabled
                    if classify_enabled and yolo_detector is None:
                        print("  Loading YOLO...")
                        yolo_detector = SkyDetector(model_path=args.model,
                                                     confidence_threshold=args.confidence)
                    print(f"  YOLO: {'ON' if classify_enabled else 'OFF'}")
                elif key == ord("s"):
                    screenshot_count += 1
                    filename = f"v5_screenshot_{screenshot_count:03d}.jpg"
                    cv2.imwrite(filename, annotated)
                    print(f"  Screenshot: {filename}")
                elif key == ord(" "):
                    paused = not paused
                    print(f"  {'PAUSED' if paused else 'RESUMED'}")
                elif key == ord("+") or key == ord("="):
                    canny_low = max(5, canny_low - 5)
                    canny_high = max(canny_low + 20, canny_high - 10)
                    contrast_detector.canny_low = canny_low
                    contrast_detector.canny_high = canny_high
                    print(f"  Canny: {canny_low}/{canny_high} (more sensitive)")
                elif key == ord("-"):
                    canny_low = min(150, canny_low + 5)
                    canny_high = min(300, canny_high + 10)
                    contrast_detector.canny_low = canny_low
                    contrast_detector.canny_high = canny_high
                    print(f"  Canny: {canny_low}/{canny_high} (less sensitive)")
            else:
                time.sleep(0.01)

    except KeyboardInterrupt:
        print("\nInterrupted.")

    finally:
        cap.release()
        if not args.no_display:
            cv2.destroyAllWindows()
        print("Done.")


if __name__ == "__main__":
    main()
