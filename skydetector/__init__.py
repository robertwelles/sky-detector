"""Sky Detector: find birds, drones and aircraft in video with motion, contrast and YOLO."""

from .contrast import ContrastDetector, ContrastThresholds, validate_region
from .motion import MotionDetector
from .pipeline import MODES, Detection, Pipeline
from .tracking import PersistenceTracker

__version__ = "1.0.0"
__all__ = ["ContrastDetector", "ContrastThresholds", "validate_region", "MotionDetector",
           "MODES", "Detection", "Pipeline", "PersistenceTracker"]
