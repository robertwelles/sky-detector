"""
Sky Detector - Pipeline v3
Motion detection + Smart Filter (no YOLO needed).
Finds moving objects, then uses brightness/edge/shape analysis
to separate real flying objects from cloud noise.

Usage:
    python pipeline_v3.py --source video.mp4
    python pipeline_v3.py --source video.mp4 --sensitivity ultra
    python pipeline_v3.py --source video.mp4 --filter-threshold 0.3

Controls:
    q       - Quit
    m       - Toggle motion mask overlay
    d       - Toggle debug info (show filter scores)
    s       - Screenshot
    SPACE   - Pause/resume
    +/-     - Adjust filter threshold
"""

import argparse
import time

import cv2
import numpy as np

from motion import MotionDetector, MotionRegion
from smart_filter import SmartFilter


# Sensitivity presets
SENSITIVITY_PRESETS = {
    "low": {"min_area": 500, "threshold": 40, "blur_size": 25},
    "medium": {"min_area": 150, "threshold": 25, "blur_size": 21},
    "high": {"min_area": 50, "threshold": 15, "blur_size": 15},
    "ultra": {"min_area": 20, "threshold": 10, "blur_size": 11},
}


def draw_results(frame, regions, filter_results, show_debug=False):
    """Draw detection results on the frame."""
    annotated = frame.copy()

    for i, region in enumerate(regions):
        if i not in filter_results:
            continue

        result = filter_results[i]
        x1, y1, x2, y2 = region.bbox

        if result.is_object:
            # Real object — green box
            color = (0, 255, 0)
            text = f"OBJECT ({result.score:.0%})"
            thickness = 2
        else:
            # Cloud/noise — skip drawing entirely (clean view)
            if not show_debug:
                continue
            # In debug mode, show filtered items as dim red
            color = (0, 0, 150)
            text = f"FILTERED ({result.reason})"
            thickness = 1

        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, thickness)
        cv2.circle(annotated, region.center, 3, color, -1)

        # Label
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.45
        (text_w, text_h), _ = cv2.getTextSize(text, font, font_scale, 2)

        label_y = max(y1 - 8, text_h + 5)
        cv2.rectangle(annotated, (x1, label_y - text_h - 4),
                       (x1 + text_w + 4, label_y + 4), color, -1)
        cv2.putText(annotated, text, (x1 + 2, label_y), font, font_scale, (0, 0, 0), 2)

        # Debug: show individual scores
        if show_debug and result.is_object:
            debug_lines = [
                f"bright:{result.brightness_ratio:.2f}",
                f"edge:{result.edge_score:.2f}",
                f"compact:{result.compactness:.2f}",
                f"aspect:{result.aspect_ratio:.2f}",
            ]
            for j, line in enumerate(debug_lines):
                cv2.putText(annotated, line, (x1, y2 + 14 + j * 14),
                           font, 0.35, (0, 255, 0), 1)

    return annotated


def draw_overlay(frame, regions, filter_results, fps, sensitivity,
                  filter_threshold, show_debug):
    """Draw stats overlay."""
    total_motion = len(regions)
    objects = sum(1 for r in filter_results.values() if r.is_object)
    filtered = total_motion - objects

    lines = [
        f"FPS: {fps:.1f}",
        f"Motion: {total_motion}",
        f"Objects: {objects}",
        f"Filtered: {filtered}",
        f"Sensitivity: {sensitivity}",
        f"Threshold: {filter_threshold:.2f}",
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
    parser = argparse.ArgumentParser(description="Sky Detector v3 - Motion + Smart Filter")
    parser.add_argument("--source", default=0,
                        help="Camera index, video file, or RTSP URL")
    parser.add_argument("--sensitivity", default="ultra",
                        choices=["low", "medium", "high", "ultra"],
                        help="Motion detection sensitivity (default: ultra)")
    parser.add_argument("--filter-threshold", type=float, default=0.4,
                        help="Smart filter threshold 0-1 (default: 0.4). Lower = catches more.")
    parser.add_argument("--max-object-area", type=int, default=50000,
                        help="Max pixel area for an object (default: 50000). Bigger = cloud.")
    parser.add_argument("--resize", type=int, default=960,
                        help="Resize frame width (default: 960)")
    parser.add_argument("--skip-frames", type=int, default=0,
                        help="Process every Nth frame (0 = all)")
    parser.add_argument("--show-debug", action="store_true",
                        help="Show debug info and filtered regions on startup")
    parser.add_argument("--show-mask", action="store_true",
                        help="Show motion mask overlay on startup")
    parser.add_argument("--no-display", action="store_true",
                        help="Run headless")

    args = parser.parse_args()

    # Parse source
    try:
        source = int(args.source)
    except (ValueError, TypeError):
        source = args.source

    sensitivity = args.sensitivity
    sens = SENSITIVITY_PRESETS[sensitivity]
    filter_threshold = args.filter_threshold

    # Initialize motion detector
    print(f"Motion sensitivity: {sensitivity}")
    motion_detector = MotionDetector(
        min_area=sens["min_area"],
        threshold=sens["threshold"],
        blur_size=sens["blur_size"],
        use_background_subtractor=True,
    )

    # Initialize smart filter
    print(f"Smart filter threshold: {filter_threshold}")
    smart_filter = SmartFilter(
        score_threshold=filter_threshold,
        max_area=args.max_object_area,
    )

    # Open video
    print(f"Opening: {source}")
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"Error: Could not open '{source}'.")
        return

    show_mask = args.show_mask
    show_debug = args.show_debug
    paused = False
    frame_count = 0
    total_frames_read = 0
    fps = 0.0
    fps_start_time = time.time()
    screenshot_count = 0

    print(f"\nSky Detector v3 — Motion + Smart Filter")
    print(f"Resize: {args.resize}px | Skip: {args.skip_frames}")
    print("Controls: [q] quit | [m] mask | [d] debug | [s] screenshot | [SPACE] pause | [+/-] threshold")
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

                # STAGE 1: Motion detection
                regions = motion_detector.detect(frame)

                # STAGE 2: Smart filter each region
                filter_results = {}
                for i, region in enumerate(regions):
                    result = smart_filter.analyze(frame, region.bbox, region.contour)
                    filter_results[i] = result

                # Draw
                annotated = draw_results(frame, regions, filter_results, show_debug)
                annotated = draw_overlay(
                    annotated, regions, filter_results,
                    fps, sensitivity, filter_threshold, show_debug,
                )

                # Motion mask overlay
                if show_mask:
                    mask = motion_detector.get_motion_mask(frame)
                    mask_colored = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
                    mask_colored[:, :, 0] = 0
                    mask_colored[:, :, 2] = 0
                    annotated = cv2.addWeighted(annotated, 0.7, mask_colored, 0.3, 0)

                # FPS
                frame_count += 1
                elapsed = time.time() - fps_start_time
                if elapsed >= 1.0:
                    fps = frame_count / elapsed
                    frame_count = 0
                    fps_start_time = time.time()

                # Console output
                objects = [r for r in filter_results.values() if r.is_object]
                if objects:
                    for i, region in enumerate(regions):
                        if i in filter_results and filter_results[i].is_object:
                            r = filter_results[i]
                            print(f"  OBJECT at {region.center} score={r.score:.2f} ({r.reason})")

            if not args.no_display:
                cv2.imshow("Sky Detector v3", annotated)

                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                elif key == ord("m"):
                    show_mask = not show_mask
                    print(f"  Mask: {'ON' if show_mask else 'OFF'}")
                elif key == ord("d"):
                    show_debug = not show_debug
                    print(f"  Debug: {'ON' if show_debug else 'OFF'}")
                elif key == ord("s"):
                    screenshot_count += 1
                    filename = f"v3_screenshot_{screenshot_count:03d}.jpg"
                    cv2.imwrite(filename, annotated)
                    print(f"  Screenshot: {filename}")
                elif key == ord(" "):
                    paused = not paused
                    print(f"  {'PAUSED' if paused else 'RESUMED'}")
                elif key == ord("+") or key == ord("="):
                    filter_threshold = min(1.0, filter_threshold + 0.05)
                    smart_filter.score_threshold = filter_threshold
                    print(f"  Threshold: {filter_threshold:.2f} (stricter)")
                elif key == ord("-"):
                    filter_threshold = max(0.05, filter_threshold - 0.05)
                    smart_filter.score_threshold = filter_threshold
                    print(f"  Threshold: {filter_threshold:.2f} (looser)")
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
