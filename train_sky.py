"""
Sky Detector - Sky Model Trainer
Builds a comprehensive sky color model from images and video.
Handles objects already in frame by using dominant color clustering.
Supports all sky conditions: blue, overcast, dawn, dusk, sunset, storm.

Usage:
    python train_sky.py --source sky_video.mp4          # Train from video
    python train_sky.py --source sky_photos/             # Train from image folder
    python train_sky.py --builtin                        # Generate built-in profiles
    python train_sky.py --source video.mp4 --builtin     # Both: your footage + built-in

The model is saved as sky_model.pkl and loaded by the detection pipeline.
"""

import argparse
import pickle
import sys
from pathlib import Path

import cv2
import numpy as np


# --- Built-in sky color profiles ---
# Each profile defines color clusters that represent a sky condition.
# Format: list of (mean_HSV, std_HSV) tuples per condition.
# These cover the vast majority of real-world sky appearances.

BUILTIN_SKY_PROFILES = {
    "clear_blue": [
        # Deep blue sky
        {"mean": [110, 150, 200], "std": [10, 40, 30]},
        # Light blue sky
        {"mean": [105, 80, 220], "std": [10, 30, 25]},
        # Pale blue near horizon
        {"mean": [100, 40, 230], "std": [10, 20, 20]},
    ],
    "overcast": [
        # White overcast
        {"mean": [90, 10, 210], "std": [30, 10, 30]},
        # Gray overcast
        {"mean": [90, 15, 170], "std": [30, 15, 35]},
        # Dark overcast
        {"mean": [90, 10, 130], "std": [30, 15, 35]},
    ],
    "partly_cloudy": [
        # White clouds
        {"mean": [90, 10, 240], "std": [40, 15, 15]},
        # Light gray clouds
        {"mean": [90, 15, 200], "std": [40, 15, 25]},
        # Blue between clouds
        {"mean": [108, 100, 210], "std": [12, 40, 30]},
    ],
    "dawn_dusk": [
        # Orange/amber sky
        {"mean": [15, 150, 210], "std": [10, 50, 30]},
        # Pink sky
        {"mean": [170, 80, 200], "std": [10, 40, 35]},
        # Red sky
        {"mean": [5, 160, 180], "std": [5, 50, 40]},
        # Purple/violet sky
        {"mean": [145, 60, 160], "std": [15, 35, 40]},
        # Yellow sky near horizon
        {"mean": [25, 120, 220], "std": [10, 40, 25]},
        # Deep blue above
        {"mean": [115, 120, 140], "std": [10, 40, 40]},
    ],
    "golden_hour": [
        # Warm golden
        {"mean": [20, 100, 220], "std": [10, 50, 25]},
        # Soft orange
        {"mean": [12, 80, 230], "std": [8, 40, 20]},
        # Light peach
        {"mean": [15, 50, 235], "std": [10, 30, 15]},
        # Warm blue
        {"mean": [105, 60, 200], "std": [10, 30, 30]},
    ],
    "stormy": [
        # Dark gray
        {"mean": [90, 10, 100], "std": [30, 15, 35]},
        # Very dark
        {"mean": [90, 15, 70], "std": [30, 15, 30]},
        # Greenish storm sky
        {"mean": [75, 30, 120], "std": [15, 20, 35]},
        # Blue-gray
        {"mean": [105, 25, 130], "std": [15, 20, 35]},
    ],
    "night_twilight": [
        # Deep navy
        {"mean": [115, 80, 50], "std": [10, 40, 30]},
        # Dark blue
        {"mean": [115, 60, 80], "std": [10, 30, 30]},
        # Near-black
        {"mean": [100, 20, 30], "std": [40, 20, 20]},
        # Twilight purple
        {"mean": [140, 40, 70], "std": [15, 25, 30]},
    ],
    "hazy": [
        # White haze
        {"mean": [90, 15, 220], "std": [40, 15, 20]},
        # Gray haze
        {"mean": [90, 10, 190], "std": [40, 10, 25]},
        # Blue haze
        {"mean": [105, 30, 200], "std": [15, 20, 25]},
        # Warm haze
        {"mean": [20, 25, 210], "std": [20, 20, 20]},
    ],
}


class SkyModel:
    """
    A trained sky color model that knows what sky looks like
    across many conditions. Used by the detector to find anomalies.
    """

    def __init__(self):
        # List of color clusters: each is {"mean": [H,S,V], "std": [H,S,V], "source": str}
        self.clusters = []
        self.training_sources = []

    def add_builtin_profiles(self, profiles: list = None):
        """Add built-in sky color profiles."""
        if profiles is None:
            profiles = list(BUILTIN_SKY_PROFILES.keys())

        for profile_name in profiles:
            if profile_name not in BUILTIN_SKY_PROFILES:
                print(f"  Warning: Unknown profile '{profile_name}', skipping.")
                continue

            for cluster in BUILTIN_SKY_PROFILES[profile_name]:
                self.clusters.append({
                    "mean": np.array(cluster["mean"], dtype=np.float64),
                    "std": np.array(cluster["std"], dtype=np.float64),
                    "source": f"builtin:{profile_name}",
                })

            self.training_sources.append(f"builtin:{profile_name}")
            print(f"  Added profile: {profile_name} ({len(BUILTIN_SKY_PROFILES[profile_name])} clusters)")

    def train_from_frame(self, frame: np.ndarray, source_name: str = "frame",
                          n_clusters: int = 5, outlier_percentile: float = 5.0):
        """
        Learn sky colors from a single frame.
        Uses dominant color clustering to ignore objects (treated as outliers).

        Args:
            frame: BGR image.
            source_name: Label for this training source.
            n_clusters: Number of color clusters to extract.
            outlier_percentile: Bottom percentile of pixels to discard as potential objects.
                                 Objects are darker than sky, so we remove the darkest pixels.
        """
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        h, w = hsv.shape[:2]

        # Reshape to list of pixels
        pixels = hsv.reshape(-1, 3).astype(np.float64)

        # Remove the darkest pixels (likely objects, not sky)
        brightness = pixels[:, 2]  # V channel
        min_brightness = np.percentile(brightness, outlier_percentile)
        max_brightness = np.percentile(brightness, 100 - outlier_percentile / 2)

        # Also remove very saturated dark pixels (birds are dark and not very colorful)
        mask = brightness > min_brightness
        sky_pixels = pixels[mask]

        if len(sky_pixels) < 100:
            print(f"  Warning: Not enough sky pixels in {source_name}, skipping.")
            return

        # K-means clustering to find dominant sky colors
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0)
        sky_pixels_32 = sky_pixels.astype(np.float32)

        _, labels, centers = cv2.kmeans(
            sky_pixels_32, n_clusters, None, criteria, 5, cv2.KMEANS_PP_CENTERS
        )

        # For each cluster, compute mean and std
        for i in range(n_clusters):
            cluster_pixels = sky_pixels[labels.flatten() == i]
            if len(cluster_pixels) < 50:
                continue

            cluster_mean = np.mean(cluster_pixels, axis=0)
            cluster_std = np.std(cluster_pixels, axis=0)

            # Ensure minimum std to avoid over-fitting
            cluster_std = np.maximum(cluster_std, [5, 5, 5])

            # Only add if this cluster represents a significant portion of pixels
            cluster_ratio = len(cluster_pixels) / len(sky_pixels)
            if cluster_ratio < 0.02:  # less than 2% of sky pixels
                continue

            self.clusters.append({
                "mean": cluster_mean,
                "std": cluster_std,
                "source": source_name,
            })

    def train_from_video(self, video_path: str, sample_interval: int = 30,
                          max_frames: int = 50, n_clusters: int = 5):
        """
        Learn sky colors from a video by sampling frames at intervals.

        Args:
            video_path: Path to the video file.
            sample_interval: Sample every Nth frame.
            max_frames: Maximum number of frames to sample.
            n_clusters: Clusters per frame.
        """
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print(f"Error: Could not open '{video_path}'.")
            return

        total_video_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        print(f"  Video: {total_video_frames} frames, {fps:.1f} FPS")
        print(f"  Sampling every {sample_interval} frames (up to {max_frames} samples)...")

        frame_idx = 0
        samples = 0

        while samples < max_frames:
            ret, frame = cap.read()
            if not ret:
                break

            frame_idx += 1
            if frame_idx % sample_interval != 0:
                continue

            # Resize for faster processing
            h, w = frame.shape[:2]
            if w > 640:
                scale = 640 / w
                frame = cv2.resize(frame, (640, int(h * scale)))

            self.train_from_frame(
                frame,
                source_name=f"video:{Path(video_path).name}:frame{frame_idx}",
                n_clusters=n_clusters,
            )
            samples += 1

            if samples % 10 == 0:
                print(f"  Processed {samples} frames...")

        cap.release()
        self.training_sources.append(f"video:{Path(video_path).name}")
        print(f"  Sampled {samples} frames, extracted {len(self.clusters)} total clusters.")

    def train_from_images(self, image_dir: str, n_clusters: int = 5):
        """Learn sky colors from a folder of sky images."""
        img_dir = Path(image_dir)
        extensions = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".webp"}
        images = [p for p in sorted(img_dir.iterdir()) if p.suffix.lower() in extensions]

        if not images:
            print(f"No images found in '{image_dir}'.")
            return

        print(f"  Found {len(images)} images...")

        for img_path in images:
            frame = cv2.imread(str(img_path))
            if frame is None:
                continue

            # Resize for faster processing
            h, w = frame.shape[:2]
            if w > 640:
                scale = 640 / w
                frame = cv2.resize(frame, (640, int(h * scale)))

            self.train_from_frame(
                frame,
                source_name=f"image:{img_path.name}",
                n_clusters=n_clusters,
            )

        self.training_sources.append(f"images:{image_dir}")
        print(f"  Processed {len(images)} images, {len(self.clusters)} total clusters.")

    def consolidate(self, max_clusters: int = 100):
        """
        Merge similar clusters to keep the model compact.
        Removes near-duplicate clusters that are very close in color space.
        """
        if len(self.clusters) <= max_clusters:
            return

        print(f"  Consolidating {len(self.clusters)} clusters to ~{max_clusters}...")

        # Extract means as array
        means = np.array([c["mean"] for c in self.clusters])

        # K-means to merge similar clusters
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0)
        means_32 = means.astype(np.float32)

        _, labels, centers = cv2.kmeans(
            means_32, max_clusters, None, criteria, 5, cv2.KMEANS_PP_CENTERS
        )

        # For each merged cluster, compute combined std
        new_clusters = []
        for i in range(max_clusters):
            member_indices = np.where(labels.flatten() == i)[0]
            if len(member_indices) == 0:
                continue

            # Combine means and stds
            member_means = means[member_indices]
            member_stds = np.array([self.clusters[j]["std"] for j in member_indices])

            combined_mean = np.mean(member_means, axis=0)
            # Combined std accounts for both within-cluster and between-cluster variance
            combined_std = np.sqrt(
                np.mean(member_stds ** 2, axis=0) +
                np.var(member_means, axis=0)
            )
            combined_std = np.maximum(combined_std, [5, 5, 5])

            new_clusters.append({
                "mean": combined_mean,
                "std": combined_std,
                "source": "consolidated",
            })

        self.clusters = new_clusters
        print(f"  Consolidated to {len(self.clusters)} clusters.")

    def save(self, path: str = "sky_model.pkl"):
        """Save the model to disk."""
        data = {
            "clusters": [
                {
                    "mean": c["mean"].tolist(),
                    "std": c["std"].tolist(),
                    "source": c["source"],
                }
                for c in self.clusters
            ],
            "training_sources": self.training_sources,
        }
        with open(path, "wb") as f:
            pickle.dump(data, f)
        print(f"\nModel saved to: {path}")
        print(f"  {len(self.clusters)} sky color clusters")
        print(f"  Sources: {', '.join(self.training_sources)}")

    @classmethod
    def load(cls, path: str = "sky_model.pkl") -> "SkyModel":
        """Load a model from disk."""
        with open(path, "rb") as f:
            data = pickle.load(f)

        model = cls()
        model.clusters = [
            {
                "mean": np.array(c["mean"]),
                "std": np.array(c["std"]),
                "source": c["source"],
            }
            for c in data["clusters"]
        ]
        model.training_sources = data.get("training_sources", [])
        print(f"Loaded sky model: {len(model.clusters)} clusters from {path}")
        return model

    def is_sky_pixel(self, hsv_pixel: np.ndarray, tolerance: float = 2.5) -> bool:
        """
        Check if a single HSV pixel matches any sky cluster.

        Args:
            hsv_pixel: [H, S, V] array.
            tolerance: Number of standard deviations to allow.

        Returns:
            True if the pixel looks like sky.
        """
        for cluster in self.clusters:
            diff = np.abs(hsv_pixel - cluster["mean"])
            # Handle hue wraparound (0 and 180 are close)
            diff[0] = min(diff[0], 180 - diff[0])
            if np.all(diff < tolerance * cluster["std"]):
                return True
        return False

    def get_sky_mask(self, frame: np.ndarray, tolerance: float = 2.5) -> np.ndarray:
        """
        Create a mask where white = sky, black = not sky.
        Vectorized for performance.

        Args:
            frame: BGR image.
            tolerance: How many stds from cluster mean to accept as sky.

        Returns:
            Binary mask (uint8).
        """
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV).astype(np.float64)

        sky_mask = np.zeros(frame.shape[:2], dtype=np.uint8)

        for cluster in self.clusters:
            mean = cluster["mean"]
            std = cluster["std"]

            # Compute distance from cluster center in units of std
            diff = np.abs(hsv - mean)

            # Handle hue wraparound
            diff[:, :, 0] = np.minimum(diff[:, :, 0], 180 - diff[:, :, 0])

            # Check if within tolerance * std for all channels
            within = np.all(diff < tolerance * std, axis=2)

            sky_mask[within] = 255

        return sky_mask

    def summary(self):
        """Print a summary of the model."""
        print(f"\n{'='*50}")
        print(f"SKY MODEL SUMMARY")
        print(f"  Total clusters: {len(self.clusters)}")
        print(f"  Training sources: {len(self.training_sources)}")
        for src in self.training_sources:
            print(f"    - {src}")

        # Group by source type
        source_types = {}
        for c in self.clusters:
            src = c["source"].split(":")[0]
            source_types[src] = source_types.get(src, 0) + 1

        print(f"  Clusters by source:")
        for src, count in source_types.items():
            print(f"    {src}: {count}")
        print(f"{'='*50}\n")


def main():
    parser = argparse.ArgumentParser(
        description="Train a sky color model for anomaly detection",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python train_sky.py --builtin                              # Built-in profiles only
  python train_sky.py --source video.mp4                     # Train from video
  python train_sky.py --source sky_photos/                   # Train from image folder
  python train_sky.py --source video.mp4 --builtin           # Video + built-in
  python train_sky.py --builtin --output my_model.pkl        # Custom output name
        """,
    )
    parser.add_argument("--source", help="Video file or image directory for training")
    parser.add_argument("--builtin", action="store_true",
                        help="Include built-in sky profiles (recommended)")
    parser.add_argument("--output", default="sky_model.pkl",
                        help="Output model file (default: sky_model.pkl)")
    parser.add_argument("--sample-interval", type=int, default=30,
                        help="For video: sample every Nth frame (default: 30)")
    parser.add_argument("--max-frames", type=int, default=50,
                        help="For video: max frames to sample (default: 50)")
    parser.add_argument("--clusters-per-frame", type=int, default=5,
                        help="Color clusters to extract per frame (default: 5)")
    parser.add_argument("--max-clusters", type=int, default=100,
                        help="Max clusters in final model (default: 100)")

    args = parser.parse_args()

    if not args.source and not args.builtin:
        print("Error: Provide --source, --builtin, or both.")
        parser.print_help()
        sys.exit(1)

    model = SkyModel()

    # Add built-in profiles
    if args.builtin:
        print("\nAdding built-in sky profiles...")
        model.add_builtin_profiles()

    # Train from source
    if args.source:
        source = Path(args.source)
        if not source.exists():
            print(f"Error: '{args.source}' not found.")
            sys.exit(1)

        if source.is_dir():
            print(f"\nTraining from images in '{args.source}'...")
            model.train_from_images(str(source), n_clusters=args.clusters_per_frame)
        else:
            print(f"\nTraining from video '{args.source}'...")
            model.train_from_video(
                str(source),
                sample_interval=args.sample_interval,
                max_frames=args.max_frames,
                n_clusters=args.clusters_per_frame,
            )

    # Consolidate
    model.consolidate(max_clusters=args.max_clusters)

    # Summary and save
    model.summary()
    model.save(args.output)


if __name__ == "__main__":
    main()
