"""
Sky Detector - Anomaly Pipeline
Detects flying objects by finding anything that doesn't look like sky.
Optionally combines with motion detection for maximum coverage.

Usage:
    python pipeline_v2.py --source video.mp4
    python pipeline_v2.py --source video.mp4 --mode anomaly       (sky color only)
    python pipeline_v2.py --source video.mp4 --mode motion        (motion only)
    python pipeline_v2.py --source video.mp4 --mode combined      (both)

Controls:
    q       - Quit
    m       - Toggle anomaly mask overlay
    c       - Toggle YOLO classification on/off
    s       - Screenshot
    SPACE   - Pause/resume
    +/-     - Adjust anomaly strictness
"""

import argparse
import time

import cv2
import numpy as np

from sky_anomaly import SkyAnomalyDetector, SkyAnomaly
from motion import MotionDetector, MotionRegion
from detector import SkyDetector


def crop_region(frame: np.ndarray, bbox: tuple, padding: int = 40) -> tuple:
    """Crop a region from the frame with padding for YOLO."""
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = bbox

    x1_pad = max(0, x1 - padding)
    y1_pad = max(0, y1 - padding)
    x2_pad = min(w, x2 + padding)
    y2_pad = min(h, y2 + padding)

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


def merge_detections(anomalies: list, motion_regions: list, overlap_thresh: float = 0.3) -> list:
    """
    Merge detections from anomaly and motion detectors.
    Removes duplicates where bounding boxes overlap significantly.
    Returns list of (bbox, source) tuples.
    """
    all_detections = []

    # Add anomaly detections
    for a in anomalies:
        all_detections.append((a.bbox, "anomaly", a.area))

    # Add motion detections, skip if overlapping with anomaly
    for m in motion_regions:
        overlaps = False
        for a in anomalies:
            # Check IoU (intersection over union)
            ax1, ay1, ax2, ay2 = a.bbox
            mx1, my1, mx2, my2 = m.bbox

            ix1 = max(ax1, mx1)
            iy1 = max(ay1, my1)
            ix2 = min(ax2, mx2)
            iy2 = min(ay2, my2)

            if ix1 < ix2 and iy1 < iy2:
                intersection = (ix2 - ix1) * (iy2 - iy1)
                area_m = (mx2 - mx1) * (my2 - my1)
                if area_m > 0 and intersection / area_m > overlap_thresh:
                    overlaps = True
                    break

        if not overlaps:
            all_detections.append((m.bbox, "motion", m.area))

    return all_detections


def draw_detections(frame: np.ndarray, detections: list, classifications: dict) -> np.ndarray:
    """Draw detection results on the frame."""
    annotated = frame.copy()

    for i, (bbox, source, area) in enumerate(detections):
        x1, y1, x2, y2 = bbox

        if i in classifications:
            label, conf = classifications[i]
            color = (0, 255, 0)  # green for classified
            text = f"{label.upper()} {conf:.0%}"
        elif source == "anomaly":
            color = (0, 100, 255)  # dark orange for anomaly
            text = f"NOT-SKY ({area})"
        else:
            color = (0, 165, 255)  # light orange for motion
            text = f"MOTION ({area})"

        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
        cv2.circle(annotated, ((x1+x2)//2, (y1+y2)//2), 3, color, -1)

        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.45
        (text_w, text_h), _ = cv2.getTextSize(text, font, font_scale, 2)

        label_y = max(y1 - 8, text_h + 5)
        cv2.rectangle(annotated, (x1, label_y - text_h - 4), (x1 + text_w + 4, label_y + 4), color, -1)
        cv2.putText(annotated, text, (x1 + 2, label_y), font, font_scale, (0, 0, 0), 2)

    return annotated


def draw_overlay(frame: np.ndarray, detections: list, classifications: dict,
                 fps: float, classify_enabled: bool, mode: str, strictness: float) -> np.ndarray:
    """Draw stats overlay."""
    classified_count = len(classifications)
    total_count = len(detections)

    lines = [
        f"FPS: {fps:.1f}",
        f"Detected: {total_count}",
        f"Classified: {classified_count}",
        f"Mode: {mode}",
        f"Strictness: {strictness:.1f}",
        f"YOLO: {'ON' if classify_enabled else 'OFF'}",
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
    parser = argparse.ArgumentParser(description="Sky Detector v2 - Anomaly + Motion + YOLO Pipeline")
    parser.add_argument("--source", default=0,
                        help="Camera index, video file, or RTSP URL (default: 0)")
    parser.add_argument("--model", default="yolov8s.pt",
                        help="YOLO model for classification (default: yolov8s.pt)")
    parser.add_argument("--mode", default="anomaly",
                        choices=["anomaly", "motion", "combined"],
                        help="Detection mode (default: anomaly)")
    parser.add_argument("--confidence", type=float, default=0.2,
                        help="YOLO confidence threshold (default: 0.2)")
    parser.add_argument("--no-classify", action="store_true",
                        help="Disable YOLO classification")
    parser.add_argument("--show-mask", action="store_true",
                        help="Show anomaly/motion mask overlay on startup")
    parser.add_argument("--resize", type=int, default=960,
                        help="Resize frame width for processing (default: 960)")
    parser.add_argument("--skip-frames", type=int, default=0,
                        help="Process every Nth frame (0 = all)")
    parser.add_argument("--strictness", type=float, default=2.5,
                        help="Anomaly strictness (default: 2.5). Lower = stricter (catches more).")
    parser.add_argument("--min-area", type=int, default=30,
                        help="Minimum pixel area for detection (default: 30)")
    parser.add_argument("--max-brightness", type=int, default=255,
                        help="Max brightness for detected objects 0-255 (default: 255). Lower = only darker objects.")
    parser.add_argument("--no-display", action="store_true",
                        help="Run headless")
    parser.add_argument("--adaptive", action="store_true", default=True,
                        help="Adaptive sky color learning (default: on)")
    parser.add_argument("--fixed-sky", action="store_true",
                        help="Use fixed sky color ranges instead of adaptive")
    parser.add_argument("--sky-model", default=None,
                        help="Path to trained sky model file (e.g. sky_model.pkl)")
    parser.add_argument("--tolerance", type=float, default=2.5,
                        help="Sky model tolerance (default: 2.5). Lower = stricter.")

    args = parser.parse_args()

    # Parse source
    try:
        source = int(args.source)
    except (ValueError, TypeError):
        source = args.source

    strictness = args.strictness
    use_adaptive = not args.fixed_sky

    # Load sky model if provided
    sky_model = None
    if args.sky_model:
        from train_sky import SkyModel
        print(f"Loading sky model: {args.sky_model}...")
        sky_model = SkyModel.load(args.sky_model)

    # Initialize anomaly detector
    anomaly_detector = None
    if args.mode in ("anomaly", "combined"):
        if sky_model:
            print(f"Using trained sky model (tolerance: {args.tolerance})...")
            anomaly_detector = SkyAnomalyDetector(
                min_area=args.min_area,
                sky_model=sky_model,
                tolerance=args.tolerance,
                max_brightness=args.max_brightness,
            )
        else:
            print(f"Initializing adaptive sky detector (strictness: {strictness})...")
            anomaly_detector = SkyAnomalyDetector(
                min_area=args.min_area,
                adaptive_sky=use_adaptive,
                anomaly_std_multiplier=strictness,
                max_brightness=args.max_brightness,
            )

    # Initialize motion detector
    motion_detector = None
    if args.mode in ("motion", "combined"):
        print("Initializing motion detector...")
        motion_detector = MotionDetector(
            min_area=args.min_area,
            threshold=15,
            blur_size=15,
            use_background_subtractor=True,
            dark_only=True,
            darkness_threshold=0.95,
        )

    # Initialize YOLO
    classify_enabled = not args.no_classify
    yolo_detector = None
    if classify_enabled:
        print(f"Loading YOLO model: {args.model}...")
        yolo_detector = SkyDetector(model_path=args.model, confidence_threshold=args.confidence)

    # Open video
    print(f"Opening video source: {source}")
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"Error: Could not open '{source}'.")
        return

    show_mask = args.show_mask
    paused = False
    frame_count = 0
    total_frames_read = 0
    fps = 0.0
    fps_start_time = time.time()
    screenshot_count = 0
    max_yolo_per_frame = 5

    print(f"\nSky Detector v2 - Mode: {args.mode}")
    print(f"Resize: {args.resize}px | Skip: {args.skip_frames} | Adaptive: {use_adaptive}")
    print("Controls: [q] quit | [m] mask | [c] YOLO | [s] screenshot | [SPACE] pause | [+/-] strictness")
    print("-" * 60)

    try:
        while True:
            if not paused:
                ret, frame = cap.read()
                if not ret:
                    print("End of video stream.")
                    break

                total_frames_read += 1
                if args.skip_frames > 0 and total_frames_read % (args.skip_frames + 1) != 0:
                    continue

                # Resize for performance
                orig_h, orig_w = frame.shape[:2]
                if orig_w > args.resize:
                    scale = args.resize / orig_w
                    frame = cv2.resize(frame, (args.resize, int(orig_h * scale)))

                # STAGE 1: Detect anomalies and/or motion
                anomalies = []
                motion_regions = []

                if anomaly_detector:
                    anomalies = anomaly_detector.detect(frame)

                if motion_detector:
                    motion_regions = motion_detector.detect(frame)

                # Merge detections if combined mode
                if args.mode == "combined":
                    all_detections = merge_detections(anomalies, motion_regions)
                elif args.mode == "anomaly":
                    all_detections = [(a.bbox, "anomaly", a.area) for a in anomalies]
                else:
                    all_detections = [(m.bbox, "motion", m.area) for m in motion_regions]

                # STAGE 2: YOLO classification
                classifications = {}
                if classify_enabled and yolo_detector and all_detections:
                    for i, (bbox, source_type, area) in enumerate(all_detections[:max_yolo_per_frame]):
                        crop, crop_bbox = crop_region(frame, bbox, padding=40)
                        if crop.size == 0:
                            continue

                        detections = yolo_detector.detect(crop)
                        if detections:
                            best = detections[0]
                            classifications[i] = (best.label, best.confidence)

                # Draw results
                annotated = draw_detections(frame, all_detections, classifications)
                annotated = draw_overlay(
                    annotated, all_detections, classifications,
                    fps, classify_enabled, args.mode, strictness,
                )

                # Show mask overlay
                if show_mask:
                    if anomaly_detector:
                        mask = anomaly_detector.get_anomaly_mask(frame)
                    elif motion_detector:
                        mask = motion_detector.get_motion_mask(frame)
                    else:
                        mask = np.zeros(frame.shape[:2], dtype=np.uint8)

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
                if all_detections:
                    for i, (bbox, src, area) in enumerate(all_detections):
                        if i in classifications:
                            label, conf = classifications[i]
                            print(f"  [{src.upper()}] {label} ({conf:.0%}) at ({bbox[0]},{bbox[1]})")

            if not args.no_display:
                cv2.imshow("Sky Detector v2", annotated)

                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                elif key == ord("m"):
                    show_mask = not show_mask
                    print(f"  Mask: {'ON' if show_mask else 'OFF'}")
                elif key == ord("c"):
                    classify_enabled = not classify_enabled
                    if classify_enabled and yolo_detector is None:
                        yolo_detector = SkyDetector(model_path=args.model,
                                                     confidence_threshold=args.confidence)
                    print(f"  YOLO: {'ON' if classify_enabled else 'OFF'}")
                elif key == ord("s"):
                    screenshot_count += 1
                    filename = f"v2_screenshot_{screenshot_count:03d}.jpg"
                    cv2.imwrite(filename, annotated)
                    print(f"  Screenshot: {filename}")
                elif key == ord(" "):
                    paused = not paused
                    print(f"  {'PAUSED' if paused else 'RESUMED'}")
                elif key == ord("+") or key == ord("="):
                    strictness = min(5.0, strictness + 0.25)
                    if anomaly_detector:
                        anomaly_detector.anomaly_std_multiplier = strictness
                    print(f"  Strictness: {strictness:.2f} (looser)")
                elif key == ord("-"):
                    strictness = max(0.5, strictness - 0.25)
                    if anomaly_detector:
                        anomaly_detector.anomaly_std_multiplier = strictness
                    print(f"  Strictness: {strictness:.2f} (stricter)")
            else:
                time.sleep(0.01)

    except KeyboardInterrupt:
        print("\nInterrupted.")

    finally:
        cap.release()
        if not args.no_display:
            cv2.destroyAllWindows()
        print("Pipeline stopped.")


if __name__ == "__main__":
    main()
