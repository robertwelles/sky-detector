"""
Sky Detector - Pipeline v6 (Motion → Contrast → YOLO)
Designed for complex backgrounds (trees, buildings, ground clutter).

Flow:
  1. Motion detection finds anything moving
  2. Contrast analysis validates each motion region:
     - Does it have a closed-loop contour? (solid object)
     - Does it have sharp edges? (not swaying branches)
  3. Optional YOLO classifies confirmed objects

Usage:
    python pipeline_v6.py --source video.mp4
    python pipeline_v6.py --source video.mp4 --classify
    python pipeline_v6.py --source video.mp4 --sensitivity ultra

Controls:
    q       - Quit
    m       - Toggle motion mask overlay
    d       - Toggle debug info
    c       - Toggle YOLO classification
    s       - Screenshot
    SPACE   - Pause/resume
    +/-     - Adjust motion sensitivity
"""

import argparse
import time

import cv2
import numpy as np

from motion import MotionDetector
from detector import SkyDetector


SENSITIVITY_PRESETS = {
    "low": {"min_area": 500, "threshold": 40, "blur_size": 25},
    "medium": {"min_area": 150, "threshold": 25, "blur_size": 21},
    "high": {"min_area": 50, "threshold": 15, "blur_size": 15},
    "ultra": {"min_area": 20, "threshold": 10, "blur_size": 11},
}


def validate_with_contrast(frame, bbox, min_circularity=0.1, min_solidity=0.25,
                            min_steepness=3.0, canny_low=30, canny_high=100):
    """
    Validate a motion detection by checking if it contains a
    closed-loop contrast contour (solid object vs noise/branches).

    Args:
        frame: Full BGR frame.
        bbox: (x1, y1, x2, y2) of the motion region.
        min_circularity: Minimum circularity to pass.
        min_solidity: Minimum solidity to pass.
        min_steepness: Minimum edge steepness to pass.
        canny_low: Canny lower threshold.
        canny_high: Canny upper threshold.

    Returns:
        (is_valid, score, contour) — whether it passed, confidence score, best contour
    """
    x1, y1, x2, y2 = bbox
    w = x2 - x1
    h = y2 - y1

    # Add padding around the motion region
    frame_h, frame_w = frame.shape[:2]
    pad = max(w, h, 10)
    px1 = max(0, x1 - pad)
    py1 = max(0, y1 - pad)
    px2 = min(frame_w, x2 + pad)
    py2 = min(frame_h, y2 + pad)

    crop = frame[py1:py2, px1:px2]
    if crop.size == 0:
        return False, 0.0, None

    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)

    # Edge detection on the cropped region
    edges = cv2.Canny(gray, canny_low, canny_high)

    # Close small gaps
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    edges = cv2.dilate(edges, kernel, iterations=1)
    edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)

    # Find contours
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    best_score = 0.0
    best_contour = None

    for contour in contours:
        area = cv2.contourArea(contour)
        if area < 10:
            continue

        perimeter = cv2.arcLength(contour, closed=True)
        if perimeter == 0:
            continue

        circularity = (4 * np.pi * area) / (perimeter ** 2)
        if circularity < min_circularity:
            continue

        hull = cv2.convexHull(contour)
        hull_area = cv2.contourArea(hull)
        solidity = area / hull_area if hull_area > 0 else 0
        if solidity < min_solidity:
            continue

        # Edge steepness check
        inside_mask = np.zeros(gray.shape, dtype=np.uint8)
        cv2.drawContours(inside_mask, [contour], -1, 255, -1)
        erode_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        inside_eroded = cv2.erode(inside_mask, erode_kernel, iterations=1)

        outside_dilated = cv2.dilate(inside_mask, erode_kernel, iterations=1)
        outside_mask = cv2.subtract(outside_dilated, inside_mask)

        inside_pixels = gray[inside_eroded > 0]
        outside_pixels = gray[outside_mask > 0]

        if len(inside_pixels) > 0 and len(outside_pixels) > 0:
            steepness = abs(float(np.mean(outside_pixels)) - float(np.mean(inside_pixels)))
        else:
            steepness = 0.0

        if steepness < min_steepness:
            continue

        # Score: combination of circularity, solidity, and steepness
        score = (circularity * 0.3 + solidity * 0.3 + min(steepness / 30.0, 1.0) * 0.4)

        if score > best_score:
            best_score = score
            # Offset contour back to full frame coordinates
            best_contour = contour + np.array([px1, py1])

    is_valid = best_score > 0
    return is_valid, best_score, best_contour


def draw_results(frame, detections, classifications=None, show_debug=False):
    """Draw validated detections on the frame."""
    annotated = frame.copy()
    font = cv2.FONT_HERSHEY_SIMPLEX

    for i, det in enumerate(detections):
        bbox = det["bbox"]
        score = det["score"]
        contour = det["contour"]
        x1, y1, x2, y2 = bbox

        if classifications and i in classifications:
            label, conf = classifications[i]
            color = (0, 255, 0)  # green for classified
            text = f"{label.upper()} {conf:.0%}"
        else:
            color = (0, 255, 0)  # green for validated
            text = f"OBJECT ({score:.0%})"

        # Draw contour if available, otherwise bounding box
        if contour is not None:
            cv2.drawContours(annotated, [contour], -1, color, 2)
        else:
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)

        center = ((x1 + x2) // 2, (y1 + y2) // 2)
        cv2.circle(annotated, center, 3, color, -1)

        # Label
        font_scale = 0.45
        (text_w, text_h), _ = cv2.getTextSize(text, font, font_scale, 2)
        label_y = max(y1 - 8, text_h + 5)
        cv2.rectangle(annotated, (x1, label_y - text_h - 4),
                       (x1 + text_w + 4, label_y + 4), color, -1)
        cv2.putText(annotated, text, (x1 + 2, label_y), font, font_scale, (0, 0, 0), 2)

        if show_debug:
            debug_lines = [
                f"score:{score:.2f}",
                f"area:{(x2-x1)*(y2-y1)}",
            ]
            for j, line in enumerate(debug_lines):
                cv2.putText(annotated, line, (x1, y2 + 14 + j * 14),
                           font, 0.35, color, 1)

    return annotated


def draw_overlay(frame, motion_count, validated_count, filtered_count,
                  fps, sensitivity, classify_enabled, show_debug):
    """Draw stats overlay."""
    lines = [
        f"FPS: {fps:.1f}",
        f"Motion: {motion_count}",
        f"Validated: {validated_count}",
        f"Filtered: {filtered_count}",
        f"Sensitivity: {sensitivity}",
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
    parser = argparse.ArgumentParser(description="Sky Detector v6 - Motion → Contrast → YOLO")
    parser.add_argument("--source", default=0,
                        help="Camera index, video file, or RTSP URL")
    parser.add_argument("--classify", action="store_true",
                        help="Enable YOLO classification")
    parser.add_argument("--model", default="yolov8s.pt",
                        help="YOLO model (default: yolov8s.pt)")
    parser.add_argument("--confidence", type=float, default=0.2,
                        help="YOLO confidence threshold (default: 0.2)")

    # Motion settings
    parser.add_argument("--sensitivity", default="high",
                        choices=["low", "medium", "high", "ultra"],
                        help="Motion detection sensitivity (default: high)")

    # Contrast validation settings
    parser.add_argument("--min-circularity", type=float, default=0.1,
                        help="Min circularity for validation (default: 0.1)")
    parser.add_argument("--min-solidity", type=float, default=0.25,
                        help="Min solidity for validation (default: 0.25)")
    parser.add_argument("--min-steepness", type=float, default=3.0,
                        help="Min edge steepness for validation (default: 3.0)")
    parser.add_argument("--canny-low", type=int, default=30,
                        help="Canny lower threshold (default: 30)")
    parser.add_argument("--canny-high", type=int, default=100,
                        help="Canny upper threshold (default: 100)")

    # General
    parser.add_argument("--resize", type=int, default=960,
                        help="Resize frame width (default: 960)")
    parser.add_argument("--skip-frames", type=int, default=0,
                        help="Process every Nth frame (0 = all)")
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

    sensitivity = args.sensitivity
    sens = SENSITIVITY_PRESETS[sensitivity]

    # Initialize motion detector
    print(f"Motion: {sensitivity}")
    motion_detector = MotionDetector(
        min_area=sens["min_area"],
        threshold=sens["threshold"],
        blur_size=sens["blur_size"],
        use_background_subtractor=True,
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

    show_motion = args.show_motion
    show_debug = args.show_debug
    paused = False
    frame_count = 0
    total_frames_read = 0
    fps = 0.0
    fps_start_time = time.time()
    screenshot_count = 0
    max_yolo_per_frame = 5

    print(f"\nSky Detector v6 — Motion → Contrast → YOLO")
    print(f"Resize: {args.resize}px | Skip: {args.skip_frames}")
    print("Controls: [q] quit | [m] motion | [d] debug | [c] YOLO | [s] screenshot")
    print("          [SPACE] pause | [+/-] sensitivity")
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

                # STAGE 1: Motion detection — find everything moving
                motion_regions = motion_detector.detect(frame)

                # STAGE 2: Contrast validation — check each motion region
                validated = []
                for region in motion_regions:
                    is_valid, score, contour = validate_with_contrast(
                        frame, region.bbox,
                        min_circularity=args.min_circularity,
                        min_solidity=args.min_solidity,
                        min_steepness=args.min_steepness,
                        canny_low=args.canny_low,
                        canny_high=args.canny_high,
                    )

                    if is_valid:
                        validated.append({
                            "bbox": region.bbox,
                            "center": region.center,
                            "score": score,
                            "contour": contour,
                        })

                filtered_count = len(motion_regions) - len(validated)

                # STAGE 3: YOLO classification (optional)
                classifications = {}
                if classify_enabled and yolo_detector and validated:
                    frame_h, frame_w = frame.shape[:2]

                    for i, det in enumerate(validated[:max_yolo_per_frame]):
                        x1, y1, x2, y2 = det["bbox"]
                        w = x2 - x1
                        h_box = y2 - y1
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
                        if crop.size > 0:
                            dets = yolo_detector.detect(crop)
                            if dets:
                                classifications[i] = (dets[0].label, dets[0].confidence)

                # Draw
                annotated = draw_results(frame, validated, classifications, show_debug)
                annotated = draw_overlay(
                    annotated, len(motion_regions), len(validated), filtered_count,
                    fps, sensitivity, classify_enabled, show_debug,
                )

                # Motion mask overlay
                if show_motion:
                    motion_mask = motion_detector.get_motion_mask(frame)
                    motion_colored = cv2.cvtColor(motion_mask, cv2.COLOR_GRAY2BGR)
                    motion_colored[:, :, 0] = 0
                    motion_colored[:, :, 2] = 0
                    annotated = cv2.addWeighted(annotated, 0.7, motion_colored, 0.3, 0)

                # FPS
                frame_count += 1
                elapsed = time.time() - fps_start_time
                if elapsed >= 1.0:
                    fps = frame_count / elapsed
                    frame_count = 0
                    fps_start_time = time.time()

                # Console output
                for i, det in enumerate(validated):
                    if i in classifications:
                        label, conf = classifications[i]
                        print(f"  [{label.upper()} {conf:.0%}] at {det['center']} score={det['score']:.2f}")
                    else:
                        print(f"  [OBJECT] at {det['center']} score={det['score']:.2f}")

            if not args.no_display:
                cv2.imshow("Sky Detector v6", annotated)

                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                elif key == ord("m"):
                    show_motion = not show_motion
                    print(f"  Motion mask: {'ON' if show_motion else 'OFF'}")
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
                    filename = f"v6_screenshot_{screenshot_count:03d}.jpg"
                    cv2.imwrite(filename, annotated)
                    print(f"  Screenshot: {filename}")
                elif key == ord(" "):
                    paused = not paused
                    print(f"  {'PAUSED' if paused else 'RESUMED'}")
                elif key == ord("+") or key == ord("="):
                    levels = list(SENSITIVITY_PRESETS.keys())
                    idx = levels.index(sensitivity)
                    if idx < len(levels) - 1:
                        sensitivity = levels[idx + 1]
                        s = SENSITIVITY_PRESETS[sensitivity]
                        motion_detector = MotionDetector(
                            min_area=s["min_area"], threshold=s["threshold"],
                            blur_size=s["blur_size"], use_background_subtractor=True,
                        )
                        print(f"  Sensitivity: {sensitivity}")
                elif key == ord("-"):
                    levels = list(SENSITIVITY_PRESETS.keys())
                    idx = levels.index(sensitivity)
                    if idx > 0:
                        sensitivity = levels[idx - 1]
                        s = SENSITIVITY_PRESETS[sensitivity]
                        motion_detector = MotionDetector(
                            min_area=s["min_area"], threshold=s["threshold"],
                            blur_size=s["blur_size"], use_background_subtractor=True,
                        )
                        print(f"  Sensitivity: {sensitivity}")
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
