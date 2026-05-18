"""
Sky Detector - Image/Folder Classifier
Analyze saved images for aerial objects.

Usage:
    python classify.py image.jpg
    python classify.py ./photos/
    python classify.py image.jpg --aerial-only --save
"""

import argparse
import sys
from pathlib import Path

import cv2

from detector import SkyDetector
from utils import draw_detections, save_detection_log


SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".webp"}


def process_image(detector: SkyDetector, image_path: str, aerial_only: bool = False,
                   save_annotated: bool = False, output_dir: str = "output") -> list:
    """Process a single image and optionally save the annotated result."""
    print(f"\nAnalyzing: {image_path}")

    # Run detection
    detections = detector.detect_from_path(image_path, aerial_only=aerial_only)

    # Print results
    if detections:
        print(f"  Found {len(detections)} object(s):")
        for det in detections:
            print(f"    {det}")
    else:
        print("  No objects detected.")

    # Save annotated image
    if save_annotated and detections:
        frame = cv2.imread(image_path)
        annotated = draw_detections(frame, detections)

        out_path = Path(output_dir)
        out_path.mkdir(exist_ok=True)

        filename = f"detected_{Path(image_path).stem}.jpg"
        save_path = str(out_path / filename)
        cv2.imwrite(save_path, annotated)
        print(f"  Saved annotated image: {save_path}")

    return detections


def main():
    parser = argparse.ArgumentParser(
        description="Sky Detector - Analyze images for aerial objects",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python classify.py photo.jpg                    # Analyze a single image
  python classify.py ./sky_photos/                # Analyze all images in a folder
  python classify.py photo.jpg --aerial-only      # Only show aerial objects
  python classify.py photo.jpg --save             # Save annotated image
  python classify.py photo.jpg --model yolov8s.pt # Use a larger model
        """,
    )
    parser.add_argument("input", help="Path to an image file or directory of images")
    parser.add_argument("--aerial-only", action="store_true",
                        help="Only show aerial objects (birds, planes, kites)")
    parser.add_argument("--save", action="store_true",
                        help="Save annotated images to output directory")
    parser.add_argument("--output-dir", default="output",
                        help="Directory for annotated images (default: output)")
    parser.add_argument("--model", default="yolov8n.pt",
                        help="YOLO model to use (default: yolov8n.pt)")
    parser.add_argument("--confidence", type=float, default=0.35,
                        help="Minimum confidence threshold (default: 0.35)")
    parser.add_argument("--log", action="store_true",
                        help="Save detection logs to logs/ directory")

    args = parser.parse_args()
    input_path = Path(args.input)

    if not input_path.exists():
        print(f"Error: '{args.input}' not found.")
        sys.exit(1)

    # Initialize detector
    detector = SkyDetector(model_path=args.model, confidence_threshold=args.confidence)

    # Collect image paths
    if input_path.is_dir():
        image_paths = [
            str(p) for p in sorted(input_path.iterdir())
            if p.suffix.lower() in SUPPORTED_EXTENSIONS
        ]
        if not image_paths:
            print(f"No supported images found in '{args.input}'.")
            sys.exit(1)
        print(f"Found {len(image_paths)} image(s) in '{args.input}'.")
    else:
        image_paths = [str(input_path)]

    # Process all images
    all_detections = []
    for img_path in image_paths:
        dets = process_image(
            detector, img_path,
            aerial_only=args.aerial_only,
            save_annotated=args.save,
            output_dir=args.output_dir,
        )
        all_detections.extend(dets)

        if args.log:
            save_detection_log(dets, img_path)

    # Summary
    print(f"\n{'='*50}")
    print(f"SUMMARY")
    print(f"  Images processed: {len(image_paths)}")
    print(f"  Total detections: {len(all_detections)}")
    print(f"  Aerial objects:   {sum(1 for d in all_detections if d.is_aerial)}")

    # Breakdown by label
    from collections import Counter
    label_counts = Counter(d.label for d in all_detections)
    if label_counts:
        print(f"  Breakdown:")
        for label, count in label_counts.most_common():
            print(f"    {label}: {count}")


if __name__ == "__main__":
    main()
