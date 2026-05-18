"""
Sky Detector - Live Camera Feed
Real-time aerial object detection from a webcam or camera.

Usage:
    python live_feed.py                    # Default webcam
    python live_feed.py --source 1         # Camera index 1
    python live_feed.py --source video.mp4 # Video file
    python live_feed.py --source rtsp://...  # RTSP stream

Controls:
    q       - Quit
    a       - Toggle aerial-only mode
    s       - Screenshot (save current frame)
    SPACE   - Pause/resume
"""

import argparse
import time

import cv2

from detector import SkyDetector
from utils import draw_detections, draw_stats_overlay, save_detection_log


def main():
    parser = argparse.ArgumentParser(description="Sky Detector - Live Camera Feed")
    parser.add_argument("--source", default=0,
                        help="Camera index, video file, or RTSP URL (default: 0)")
    parser.add_argument("--model", default="yolov8n.pt",
                        help="YOLO model to use (default: yolov8n.pt)")
    parser.add_argument("--confidence", type=float, default=0.35,
                        help="Minimum confidence threshold (default: 0.35)")
    parser.add_argument("--aerial-only", action="store_true",
                        help="Only show aerial objects")
    parser.add_argument("--resolution", default="1280x720",
                        help="Camera resolution WxH (default: 1280x720)")
    parser.add_argument("--no-display", action="store_true",
                        help="Run without display window (headless mode)")

    args = parser.parse_args()

    # Parse resolution
    try:
        res_w, res_h = map(int, args.resolution.split("x"))
    except ValueError:
        print("Invalid resolution format. Use WxH, e.g., 1280x720")
        return

    # Parse source (int for camera index, string for file/url)
    try:
        source = int(args.source)
    except (ValueError, TypeError):
        source = args.source

    # Initialize detector
    detector = SkyDetector(model_path=args.model, confidence_threshold=args.confidence)

    # Open camera/video
    print(f"Opening video source: {source}")
    cap = cv2.VideoCapture(source)

    if not cap.isOpened():
        print(f"Error: Could not open video source '{source}'.")
        print("Tips:")
        print("  - For webcam, try --source 0 or --source 1")
        print("  - For video file, check the path exists")
        print("  - For RTSP, check the URL and network")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, res_w)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, res_h)

    aerial_only = args.aerial_only
    paused = False
    frame_count = 0
    fps = 0.0
    fps_start_time = time.time()
    screenshot_count = 0

    print("\nSky Detector - Live Feed")
    print("Controls: [q] quit | [a] toggle aerial-only | [s] screenshot | [SPACE] pause")
    print("-" * 50)

    try:
        while True:
            if not paused:
                ret, frame = cap.read()
                if not ret:
                    print("End of video stream.")
                    break

                # Run detection
                detections = detector.detect(frame, aerial_only=aerial_only)

                # Draw annotations
                annotated = draw_detections(frame, detections)
                annotated = draw_stats_overlay(annotated, detections, fps=fps)

                # Add mode indicator
                if aerial_only:
                    cv2.putText(annotated, "AERIAL ONLY", (annotated.shape[1] - 180, 30),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 200, 255), 2)

                # Calculate FPS
                frame_count += 1
                elapsed = time.time() - fps_start_time
                if elapsed >= 1.0:
                    fps = frame_count / elapsed
                    frame_count = 0
                    fps_start_time = time.time()

                # Print detections to console
                aerial_dets = [d for d in detections if d.is_aerial]
                if aerial_dets:
                    for d in aerial_dets:
                        print(f"  DETECTED: {d}")

            if not args.no_display:
                cv2.imshow("Sky Detector - Live", annotated)

                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    print("\nQuitting...")
                    break
                elif key == ord("a"):
                    aerial_only = not aerial_only
                    mode = "AERIAL ONLY" if aerial_only else "ALL OBJECTS"
                    print(f"\n  Mode switched to: {mode}")
                elif key == ord("s"):
                    screenshot_count += 1
                    filename = f"screenshot_{screenshot_count:03d}.jpg"
                    cv2.imwrite(filename, annotated)
                    print(f"\n  Screenshot saved: {filename}")
                    save_detection_log(detections, filename)
                elif key == ord(" "):
                    paused = not paused
                    print(f"\n  {'PAUSED' if paused else 'RESUMED'}")
            else:
                # Headless mode — small delay to avoid maxing CPU
                time.sleep(0.01)

    except KeyboardInterrupt:
        print("\nInterrupted by user.")

    finally:
        cap.release()
        if not args.no_display:
            cv2.destroyAllWindows()
        print("Sky Detector stopped.")


if __name__ == "__main__":
    main()
