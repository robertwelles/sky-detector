"""
Sky Detector - Drone Detection with Pre-trained Model
Downloads and runs a YOLOv8 model specifically trained to detect drones.

Usage:
    python drone_detect.py --source video.mp4
    python drone_detect.py --source video.mp4 --confidence 0.3

First run downloads the model weights (~130MB). Subsequent runs use cached weights.

Controls:
    q       - Quit
    s       - Screenshot
    SPACE   - Pause/resume
"""

import argparse
import os
import time
import urllib.request

import cv2
from ultralytics import YOLO


MODEL_URL = "https://huggingface.co/doguilmak/Drone-Detection-YOLOv8x/resolve/main/weight/best.pt"
MODEL_PATH = "drone_yolov8x_best.pt"


def download_model():
    """Download the pre-trained drone detection model if not already cached."""
    if os.path.exists(MODEL_PATH):
        print(f"Model already downloaded: {MODEL_PATH}")
        return

    print(f"Downloading drone detection model (~130MB)...")
    print(f"Source: {MODEL_URL}")
    urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
    print(f"Model saved to: {MODEL_PATH}")


def main():
    parser = argparse.ArgumentParser(description="Drone Detection - Pre-trained YOLOv8")
    parser.add_argument("--source", default=0,
                        help="Camera index, video file, or RTSP URL")
    parser.add_argument("--confidence", type=float, default=0.3,
                        help="Detection confidence threshold (default: 0.3)")
    parser.add_argument("--resize", type=int, default=960,
                        help="Resize frame width (default: 960)")
    parser.add_argument("--skip-frames", type=int, default=0,
                        help="Process every Nth frame (0 = all)")
    parser.add_argument("--no-display", action="store_true",
                        help="Run headless")

    args = parser.parse_args()

    # Download model if needed
    download_model()

    # Load the drone detection model
    print(f"Loading drone detection model...")
    model = YOLO(MODEL_PATH)
    print(f"Model loaded. Classes: {model.names}")

    # Parse source
    try:
        source = int(args.source)
    except (ValueError, TypeError):
        source = args.source

    # Open video
    print(f"Opening: {source}")
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"Error: Could not open '{source}'.")
        return

    paused = False
    frame_count = 0
    total_frames_read = 0
    fps = 0.0
    fps_start_time = time.time()
    screenshot_count = 0

    print(f"\nDrone Detection — Pre-trained YOLOv8")
    print(f"Confidence: {args.confidence} | Resize: {args.resize}px")
    print("Controls: [q] quit | [s] screenshot | [SPACE] pause")
    print("-" * 50)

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

                # Run drone detection
                results = model(frame, conf=args.confidence, verbose=False)[0]

                # Draw results
                annotated = frame.copy()
                drone_count = 0

                for box in results.boxes:
                    conf = float(box.conf[0])
                    class_id = int(box.cls[0])
                    label = model.names.get(class_id, f"class_{class_id}")

                    x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())

                    # Green for drones
                    color = (0, 255, 0)
                    text = f"{label.upper()} {conf:.0%}"
                    drone_count += 1

                    cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
                    cv2.circle(annotated, ((x1+x2)//2, (y1+y2)//2), 3, color, -1)

                    font = cv2.FONT_HERSHEY_SIMPLEX
                    font_scale = 0.5
                    (text_w, text_h), _ = cv2.getTextSize(text, font, font_scale, 2)
                    label_y = max(y1 - 8, text_h + 5)
                    cv2.rectangle(annotated, (x1, label_y - text_h - 4),
                                   (x1 + text_w + 4, label_y + 4), color, -1)
                    cv2.putText(annotated, text, (x1 + 2, label_y),
                               font, font_scale, (0, 0, 0), 2)

                    print(f"  DRONE DETECTED: {label} ({conf:.0%}) at ({x1},{y1})")

                # FPS
                frame_count += 1
                elapsed = time.time() - fps_start_time
                if elapsed >= 1.0:
                    fps = frame_count / elapsed
                    frame_count = 0
                    fps_start_time = time.time()

                # Overlay
                overlay = annotated.copy()
                cv2.rectangle(overlay, (5, 5), (180, 95), (0, 0, 0), -1)
                annotated = cv2.addWeighted(overlay, 0.6, annotated, 0.4, 0)

                cv2.putText(annotated, f"FPS: {fps:.1f}", (10, 25),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
                cv2.putText(annotated, f"Drones: {drone_count}", (10, 47),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
                cv2.putText(annotated, f"Conf: {args.confidence}", (10, 69),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
                cv2.putText(annotated, time.strftime("%H:%M:%S"), (10, 91),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

            if not args.no_display:
                cv2.imshow("Drone Detection", annotated)

                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                elif key == ord("s"):
                    screenshot_count += 1
                    filename = f"drone_screenshot_{screenshot_count:03d}.jpg"
                    cv2.imwrite(filename, annotated)
                    print(f"  Screenshot: {filename}")
                elif key == ord(" "):
                    paused = not paused
                    print(f"  {'PAUSED' if paused else 'RESUMED'}")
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
