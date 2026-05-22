"""
Sky Detector - Pipeline v4 (Contrast-Based)
Detects flying objects by finding closed-loop contrast edges.
Optionally classifies with YOLO.

Usage:
    python pipeline_v4.py --source video.mp4
    python pipeline_v4.py --source video.mp4 --classify
    python pipeline_v4.py --source video.mp4 --canny-low 20 --canny-high 80
    python pipeline_v4.py --source video.mp4 --show-edges

Controls:
    q       - Quit
    e       - Toggle edge mask overlay
    d       - Toggle debug info
    c       - Toggle YOLO classification
    s       - Screenshot
    SPACE   - Pause/resume
    +/-     - Adjust contrast sensitivity (canny threshold)
"""

import argparse
import time

import cv2
import numpy as np

from contrast_detector import ContrastDetector
from detector import SkyDetector


def draw_results(frame, objects, classifications=None, show_debug=False):
    """Draw detected objects on the frame."""
    annotated = frame.copy()

    for i, obj in enumerate(objects):
        x1, y1, x2, y2 = obj.bbox

        if classifications and i in classifications:
            label, conf = classifications[i]
            color = (0, 255, 0)  # green for classified
            text = f"{label.upper()} {conf:.0%}"
        else:
            color = (0, 200, 255)  # orange for unclassified
            text = f"OBJECT ({obj.contrast_strength:.0f})"

        # Draw contour outline
        cv2.drawContours(annotated, [obj.contour], -1, color, 2)

        # Draw center dot
        cv2.circle(annotated, obj.center, 3, color, -1)

        # Label
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.45
        (text_w, text_h), _ = cv2.getTextSize(text, font, font_scale, 2)

        label_y = max(y1 - 8, text_h + 5)
        cv2.rectangle(annotated, (x1, label_y - text_h - 4),
                       (x1 + text_w + 4, label_y + 4), color, -1)
        cv2.putText(annotated, text, (x1 + 2, label_y), font, font_scale, (0, 0, 0), 2)

        # Debug scores
        if show_debug:
            debug_lines = [
                f"area:{obj.area}",
                f"circ:{obj.circularity:.2f}",
                f"solid:{obj.solidity:.2f}",
                f"contrast:{obj.contrast_strength:.0f}",
                f"steep:{obj.edge_steepness:.1f}",
            ]
            for j, line in enumerate(debug_lines):
                cv2.putText(annotated, line, (x1, y2 + 14 + j * 14),
                           font, 0.35, color, 1)

    return annotated


def draw_overlay(frame, objects, classifications, fps, canny_low, canny_high,
                  show_debug, classify_enabled):
    """Draw stats overlay."""
    classified_count = len(classifications) if classifications else 0

    lines = [
        f"FPS: {fps:.1f}",
        f"Objects: {len(objects)}",
        f"Classified: {classified_count}" if classify_enabled else "YOLO: OFF",
        f"Canny: {canny_low}/{canny_high}",
        f"Debug: {'ON' if show_debug else 'OFF'}",
        time.strftime("%H:%M:%S"),
    ]

    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.5
    y_offset = 22

    overlay = frame.copy()
    cv2.rectangle(overlay, (5, 5), (195, 15 + y_offset * len(lines)), (0, 0, 0), -1)
    frame = cv2.addWeighted(overlay, 0.6, frame, 0.4, 0)

    for i, line in enumerate(lines):
        cv2.putText(frame, line, (10, 22 + i * y_offset), font, font_scale, (0, 255, 0), 1)

    return frame


def main():
    parser = argparse.ArgumentParser(description="Sky Detector v4 - Contrast Edge Detection")
    parser.add_argument("--source", default=0,
                        help="Camera index, video file, or RTSP URL")
    parser.add_argument("--classify", action="store_true",
                        help="Enable YOLO classification on detected objects")
    parser.add_argument("--model", default="yolov8s.pt",
                        help="YOLO model (default: yolov8s.pt)")
    parser.add_argument("--confidence", type=float, default=0.2,
                        help="YOLO confidence threshold (default: 0.2)")
    parser.add_argument("--canny-low", type=int, default=30,
                        help="Canny edge lower threshold (default: 30). Lower = more edges.")
    parser.add_argument("--canny-high", type=int, default=100,
                        help="Canny edge upper threshold (default: 100).")
    parser.add_argument("--min-area", type=int, default=15,
                        help="Minimum object area in pixels (default: 15)")
    parser.add_argument("--max-area", type=int, default=50000,
                        help="Maximum object area (default: 50000)")
    parser.add_argument("--min-circularity", type=float, default=0.15,
                        help="Minimum circularity 0-1 (default: 0.15)")
    parser.add_argument("--min-solidity", type=float, default=0.3,
                        help="Minimum solidity 0-1 (default: 0.3)")
    parser.add_argument("--min-contrast", type=float, default=15.0,
                        help="Minimum contrast strength (default: 15.0)")
    parser.add_argument("--min-steepness", type=float, default=5.0,
                        help="Minimum edge steepness (default: 5.0). Higher = reject gradual cloud edges.")
    parser.add_argument("--resize", type=int, default=960,
                        help="Resize frame width (default: 960)")
    parser.add_argument("--skip-frames", type=int, default=0,
                        help="Process every Nth frame (0 = all)")
    parser.add_argument("--show-edges", action="store_true",
                        help="Show edge mask overlay on startup")
    parser.add_argument("--show-debug", action="store_true",
                        help="Show debug scores on startup")
    parser.add_argument("--no-display", action="store_true",
                        help="Run headless")

    args = parser.parse_args()

    # Parse source
    try:
        source = int(args.source)
    except (ValueError, TypeError):
        source = args.source

    canny_low = args.canny_low
    canny_high = args.canny_high

    # Initialize contrast detector
    print(f"Contrast detector: canny {canny_low}/{canny_high}")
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
    show_debug = args.show_debug
    paused = False
    frame_count = 0
    total_frames_read = 0
    fps = 0.0
    fps_start_time = time.time()
    screenshot_count = 0
    max_yolo_per_frame = 5

    print(f"\nSky Detector v4 — Contrast Edge Detection")
    print(f"Resize: {args.resize}px | Skip: {args.skip_frames}")
    print("Controls: [q] quit | [e] edges | [d] debug | [c] YOLO | [s] screenshot")
    print("          [SPACE] pause | [+/-] canny sensitivity")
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

                # STAGE 1: Find closed-loop contrast objects
                objects = contrast_detector.detect(frame)

                # STAGE 2: YOLO classification (optional)
                classifications = {}
                if classify_enabled and yolo_detector and objects:
                    frame_h, frame_w = frame.shape[:2]

                    for i, obj in enumerate(objects[:max_yolo_per_frame]):
                        x1, y1, x2, y2 = obj.bbox
                        w = x2 - x1
                        h_box = y2 - y1

                        # Crop with padding
                        pad = max(w, h_box, 40)
                        cx1 = max(0, x1 - pad)
                        cy1 = max(0, y1 - pad)
                        cx2 = min(frame_w, x2 + pad)
                        cy2 = min(frame_h, y2 + pad)

                        if cx2 - cx1 < 64:
                            extra = (64 - (cx2 - cx1)) // 2
                            cx1 = max(0, cx1 - extra)
                            cx2 = min(frame_w, cx2 + extra)
                        if cy2 - cy1 < 64:
                            extra = (64 - (cy2 - cy1)) // 2
                            cy1 = max(0, cy1 - extra)
                            cy2 = min(frame_h, cy2 + extra)

                        crop = frame[cy1:cy2, cx1:cx2]
                        if crop.size == 0:
                            continue

                        detections = yolo_detector.detect(crop)
                        if detections:
                            best = detections[0]
                            classifications[i] = (best.label, best.confidence)

                # Draw
                annotated = draw_results(frame, objects, classifications, show_debug)
                annotated = draw_overlay(
                    annotated, objects, classifications,
                    fps, canny_low, canny_high, show_debug, classify_enabled,
                )

                # Edge mask overlay
                if show_edges:
                    edge_mask = contrast_detector.get_edge_mask(frame)
                    edge_colored = cv2.cvtColor(edge_mask, cv2.COLOR_GRAY2BGR)
                    edge_colored[:, :, 0] = 0
                    edge_colored[:, :, 2] = 0
                    annotated = cv2.addWeighted(annotated, 0.7, edge_colored, 0.3, 0)

                # FPS
                frame_count += 1
                elapsed = time.time() - fps_start_time
                if elapsed >= 1.0:
                    fps = frame_count / elapsed
                    frame_count = 0
                    fps_start_time = time.time()

                # Console output
                if objects:
                    for i, obj in enumerate(objects):
                        if i in classifications:
                            label, conf = classifications[i]
                            print(f"  [{label.upper()} {conf:.0%}] at {obj.center} "
                                  f"circ={obj.circularity:.2f} solid={obj.solidity:.2f}")
                        else:
                            print(f"  [OBJECT] at {obj.center} contrast={obj.contrast_strength:.0f} "
                                  f"circ={obj.circularity:.2f} solid={obj.solidity:.2f}")

            if not args.no_display:
                cv2.imshow("Sky Detector v4 - Contrast", annotated)

                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                elif key == ord("e"):
                    show_edges = not show_edges
                    print(f"  Edges: {'ON' if show_edges else 'OFF'}")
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
                    filename = f"v4_screenshot_{screenshot_count:03d}.jpg"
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
