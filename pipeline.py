"""
Sky Detector - Two-Stage Pipeline
Stage 1: Motion detection finds anything moving in the frame.
Stage 2: YOLO classifies the cropped region around each motion area.

Usage:
    python pipeline.py --source video.mp4
    python pipeline.py --source video.mp4 --sensitivity high
    python pipeline.py --source video.mp4 --no-classify  (motion only, skip YOLO)

Controls:
    q       - Quit
    m       - Toggle motion mask overlay
    c       - Toggle YOLO classification on/off
    s       - Screenshot
    SPACE   - Pause/resume
    +/-     - Increase/decrease sensitivity
"""

import argparse
import time

import cv2
import numpy as np

from motion import MotionDetector, MotionRegion
from detector import SkyDetector
from utils import draw_stats_overlay


# Sensitivity presets
SENSITIVITY_PRESETS = {
    "low": {"min_area": 500, "threshold": 40, "blur_size": 25},
    "medium": {"min_area": 150, "threshold": 25, "blur_size": 21},
    "high": {"min_area": 50, "threshold": 15, "blur_size": 15},
    "ultra": {"min_area": 20, "threshold": 10, "blur_size": 11},
}


def crop_region(frame: np.ndarray, bbox: tuple, padding: int = 40) -> tuple:
    """
    Crop a region from the frame with padding for YOLO classification.

    Args:
        frame: Full video frame.
        bbox: (x1, y1, x2, y2) bounding box.
        padding: Extra pixels around the crop for context.

    Returns:
        (cropped_frame, adjusted_bbox) - the crop and its position in the original.
    """
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = bbox

    # Add padding
    x1_pad = max(0, x1 - padding)
    y1_pad = max(0, y1 - padding)
    x2_pad = min(w, x2 + padding)
    y2_pad = min(h, y2 + padding)

    # Ensure minimum crop size for YOLO (at least 64x64)
    crop_w = x2_pad - x1_pad
    crop_h = y2_pad - y1_pad
    if crop_w < 64:
        extra = (64 - crop_w) // 2
        x1_pad = max(0, x1_pad - extra)
        x2_pad = min(w, x2_pad + extra)
    if crop_h < 64:
        extra = (64 - crop_h) // 2
        y1_pad = max(0, y1_pad - extra)
        y2_pad = min(h, y2_pad + extra)

    crop = frame[y1_pad:y2_pad, x1_pad:x2_pad]
    return crop, (x1_pad, y1_pad, x2_pad, y2_pad)


def draw_motion_regions(frame: np.ndarray, regions: list, classifications: dict = None) -> np.ndarray:
    """
    Draw motion detection results on the frame.

    Args:
        frame: Video frame to annotate.
        regions: List of MotionRegion objects.
        classifications: Dict mapping region index to (label, confidence).

    Returns:
        Annotated frame.
    """
    annotated = frame.copy()

    for i, region in enumerate(regions):
        x1, y1, x2, y2 = region.bbox

        # Check if YOLO classified this region
        if classifications and i in classifications:
            label, conf = classifications[i]
            color = (0, 255, 0)  # green for classified
            text = f"{label.upper()} {conf:.0%}"
        else:
            color = (0, 165, 255)  # orange for unclassified motion
            text = f"MOTION (area: {region.area})"

        # Draw bounding box
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)

        # Draw center dot
        cv2.circle(annotated, region.center, 4, color, -1)

        # Draw label
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.5
        (text_w, text_h), _ = cv2.getTextSize(text, font, font_scale, 2)

        label_y = max(y1 - 8, text_h + 5)
        cv2.rectangle(annotated, (x1, label_y - text_h - 4), (x1 + text_w + 4, label_y + 4), color, -1)
        cv2.putText(annotated, text, (x1 + 2, label_y), font, font_scale, (0, 0, 0), 2)

    return annotated


def draw_pipeline_overlay(frame: np.ndarray, regions: list, classifications: dict,
                          fps: float, classify_enabled: bool, sensitivity: str,
                          dark_only: bool = False) -> np.ndarray:
    """Draw stats overlay for the pipeline."""
    classified_count = len(classifications) if classifications else 0
    motion_count = len(regions)

    lines = [
        f"FPS: {fps:.1f}",
        f"Motion: {motion_count}",
        f"Classified: {classified_count}",
        f"Sensitivity: {sensitivity}",
        f"YOLO: {'ON' if classify_enabled else 'OFF'}",
        f"Dark filter: {'ON' if dark_only else 'OFF'}",
        time.strftime("%H:%M:%S"),
    ]

    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.5
    y_offset = 22

    # Semi-transparent background
    overlay = frame.copy()
    cv2.rectangle(overlay, (5, 5), (185, 15 + y_offset * len(lines)), (0, 0, 0), -1)
    frame = cv2.addWeighted(overlay, 0.6, frame, 0.4, 0)

    for i, line in enumerate(lines):
        cv2.putText(frame, line, (10, 22 + i * y_offset), font, font_scale, (0, 255, 0), 1)

    return frame


def main():
    parser = argparse.ArgumentParser(description="Sky Detector - Two-Stage Motion + YOLO Pipeline")
    parser.add_argument("--source", default=0,
                        help="Camera index, video file, or RTSP URL (default: 0)")
    parser.add_argument("--model", default="yolov8s.pt",
                        help="YOLO model for classification (default: yolov8s.pt)")
    parser.add_argument("--sensitivity", default="high",
                        choices=["low", "medium", "high", "ultra"],
                        help="Motion detection sensitivity (default: high)")
    parser.add_argument("--confidence", type=float, default=0.2,
                        help="YOLO confidence threshold (default: 0.2)")
    parser.add_argument("--no-classify", action="store_true",
                        help="Disable YOLO classification (motion detection only)")
    parser.add_argument("--show-mask", action="store_true",
                        help="Show motion mask overlay on startup")
    parser.add_argument("--resolution", default="1280x720",
                        help="Camera resolution WxH (default: 1280x720)")
    parser.add_argument("--no-display", action="store_true",
                        help="Run headless (no display window)")
    parser.add_argument("--dark-only", action="store_true",
                        help="Only detect objects darker than the sky (filters clouds/glare)")
    parser.add_argument("--darkness", type=float, default=0.8,
                        help="Darkness ratio threshold 0.0-1.0 (default: 0.8). Lower = stricter.")
    parser.add_argument("--resize", type=int, default=960,
                        help="Resize frame width for processing (default: 960). Lower = faster.")
    parser.add_argument("--skip-frames", type=int, default=0,
                        help="Process every Nth frame, skip the rest (0 = process all)")

    args = parser.parse_args()

    # Parse resolution
    try:
        res_w, res_h = map(int, args.resolution.split("x"))
    except ValueError:
        print("Invalid resolution. Use WxH format.")
        return

    # Parse source
    try:
        source = int(args.source)
    except (ValueError, TypeError):
        source = args.source

    # Get sensitivity settings
    sensitivity = args.sensitivity
    sens_settings = SENSITIVITY_PRESETS[sensitivity]

    # Initialize motion detector
    print(f"Initializing motion detector (sensitivity: {sensitivity})...")
    motion_detector = MotionDetector(
        min_area=sens_settings["min_area"],
        threshold=sens_settings["threshold"],
        blur_size=sens_settings["blur_size"],
        use_background_subtractor=True,
        dark_only=args.dark_only,
        darkness_threshold=args.darkness,
    )

    # Initialize YOLO classifier (unless disabled)
    classify_enabled = not args.no_classify
    yolo_detector = None
    if classify_enabled:
        print(f"Loading YOLO model: {args.model}...")
        yolo_detector = SkyDetector(model_path=args.model, confidence_threshold=args.confidence)

    # Open video source
    print(f"Opening video source: {source}")
    cap = cv2.VideoCapture(source)

    if not cap.isOpened():
        print(f"Error: Could not open video source '{source}'.")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, res_w)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, res_h)

    show_mask = args.show_mask
    paused = False
    frame_count = 0
    total_frames_read = 0
    fps = 0.0
    fps_start_time = time.time()
    screenshot_count = 0
    max_yolo_per_frame = 5  # limit YOLO calls to top 5 motion regions

    print("\nSky Detector - Two-Stage Pipeline")
    print(f"Resize width: {args.resize}px | Skip frames: {args.skip_frames}")
    print("Controls: [q] quit | [m] toggle mask | [c] toggle YOLO | [s] screenshot")
    print("          [SPACE] pause | [+/-] sensitivity")
    print("-" * 50)

    try:
        while True:
            if not paused:
                ret, frame = cap.read()
                if not ret:
                    print("End of video stream.")
                    break

                total_frames_read += 1

                # Skip frames for performance
                if args.skip_frames > 0 and total_frames_read % (args.skip_frames + 1) != 0:
                    continue

                # Resize frame for faster processing
                orig_h, orig_w = frame.shape[:2]
                if orig_w > args.resize:
                    scale = args.resize / orig_w
                    new_w = args.resize
                    new_h = int(orig_h * scale)
                    frame = cv2.resize(frame, (new_w, new_h))

                # STAGE 1: Motion detection
                regions = motion_detector.detect(frame)

                # STAGE 2: YOLO classification on motion regions (limit per frame)
                classifications = {}
                if classify_enabled and yolo_detector and regions:
                    for i, region in enumerate(regions[:max_yolo_per_frame]):
                        crop, crop_bbox = crop_region(frame, region.bbox, padding=40)

                        if crop.size == 0:
                            continue

                        # Run YOLO on the cropped region
                        detections = yolo_detector.detect(crop)

                        if detections:
                            # Take the highest confidence detection
                            best = detections[0]
                            classifications[i] = (best.label, best.confidence)

                # Draw results
                annotated = draw_motion_regions(frame, regions, classifications)
                annotated = draw_pipeline_overlay(
                    annotated, regions, classifications,
                    fps, classify_enabled, sensitivity, args.dark_only,
                )

                # Show motion mask overlay
                if show_mask:
                    mask = motion_detector.get_motion_mask(frame)
                    mask_colored = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
                    mask_colored[:, :, 0] = 0  # remove blue
                    mask_colored[:, :, 2] = 0  # remove red — leaves green
                    annotated = cv2.addWeighted(annotated, 0.7, mask_colored, 0.3, 0)

                # FPS calculation
                frame_count += 1
                elapsed = time.time() - fps_start_time
                if elapsed >= 1.0:
                    fps = frame_count / elapsed
                    frame_count = 0
                    fps_start_time = time.time()

                # Console output for detections
                if regions:
                    for i, region in enumerate(regions):
                        if i in classifications:
                            label, conf = classifications[i]
                            print(f"  DETECTED: {label} ({conf:.0%}) at {region.center}")
                        else:
                            print(f"  MOTION: unknown object at {region.center}, area={region.area}")

            if not args.no_display:
                cv2.imshow("Sky Detector - Pipeline", annotated)

                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    print("\nQuitting...")
                    break
                elif key == ord("m"):
                    show_mask = not show_mask
                    print(f"\n  Motion mask: {'ON' if show_mask else 'OFF'}")
                elif key == ord("c"):
                    classify_enabled = not classify_enabled
                    if classify_enabled and yolo_detector is None:
                        print("  Loading YOLO model...")
                        yolo_detector = SkyDetector(model_path=args.model,
                                                     confidence_threshold=args.confidence)
                    print(f"\n  YOLO classification: {'ON' if classify_enabled else 'OFF'}")
                elif key == ord("s"):
                    screenshot_count += 1
                    filename = f"pipeline_screenshot_{screenshot_count:03d}.jpg"
                    cv2.imwrite(filename, annotated)
                    print(f"\n  Screenshot saved: {filename}")
                elif key == ord(" "):
                    paused = not paused
                    print(f"\n  {'PAUSED' if paused else 'RESUMED'}")
                elif key == ord("+") or key == ord("="):
                    # Increase sensitivity
                    levels = list(SENSITIVITY_PRESETS.keys())
                    idx = levels.index(sensitivity)
                    if idx < len(levels) - 1:
                        sensitivity = levels[idx + 1]
                        s = SENSITIVITY_PRESETS[sensitivity]
                        motion_detector = MotionDetector(
                            min_area=s["min_area"], threshold=s["threshold"],
                            blur_size=s["blur_size"], use_background_subtractor=True,
                            dark_only=args.dark_only, darkness_threshold=args.darkness,
                        )
                        print(f"\n  Sensitivity: {sensitivity}")
                elif key == ord("-"):
                    # Decrease sensitivity
                    levels = list(SENSITIVITY_PRESETS.keys())
                    idx = levels.index(sensitivity)
                    if idx > 0:
                        sensitivity = levels[idx - 1]
                        s = SENSITIVITY_PRESETS[sensitivity]
                        motion_detector = MotionDetector(
                            min_area=s["min_area"], threshold=s["threshold"],
                            blur_size=s["blur_size"], use_background_subtractor=True,
                            dark_only=args.dark_only, darkness_threshold=args.darkness,
                        )
                        print(f"\n  Sensitivity: {sensitivity}")
            else:
                time.sleep(0.01)

    except KeyboardInterrupt:
        print("\nInterrupted by user.")

    finally:
        cap.release()
        if not args.no_display:
            cv2.destroyAllWindows()
        print("Pipeline stopped.")


if __name__ == "__main__":
    main()
