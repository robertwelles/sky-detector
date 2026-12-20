"""Synthetic-scene tests: a dark 'bird' crossing a sky gradient with soft 'clouds'."""

import cv2
import numpy as np
import pytest

from skydetector import ContrastDetector, Pipeline, PersistenceTracker, validate_region

W, H = 640, 360


def sky(t=0):
    """Blue-grey vertical gradient with a large soft cloud that drifts slowly."""
    g = np.linspace(200, 150, H, dtype=np.float32)[:, None].repeat(W, 1)
    img = np.dstack([g + 30, g + 10, g - 20]).clip(0, 255).astype(np.uint8)
    cloud = np.zeros((H, W), np.float32)
    cv2.ellipse(cloud, (200 + t, 120), (140, 50), 0, 0, 360, 1.0, -1)
    cloud = cv2.GaussianBlur(cloud, (0, 0), 25)[..., None]
    return (img * (1 - 0.3 * cloud) + 245 * 0.3 * cloud).astype(np.uint8)


def with_bird(img, x, y):
    img = img.copy()
    cv2.ellipse(img, (x, y), (9, 4), 0, 0, 360, (40, 40, 40), -1)
    return img


def test_contrast_finds_sharp_object_not_soft_cloud():
    found = ContrastDetector().detect(with_bird(sky(), 450, 250))
    assert len(found) == 1
    assert abs(found[0].center[0] - 450) < 5 and abs(found[0].center[1] - 250) < 5


def test_validate_region_rejects_empty_sky():
    assert validate_region(sky(), (300, 200, 330, 220)) is None
    assert validate_region(with_bird(sky(), 315, 210), (300, 200, 330, 220)) is not None


@pytest.mark.parametrize("mode", ["motion-contrast", "hybrid", "contrast"])
def test_pipeline_tracks_moving_bird(mode):
    p = Pipeline(mode, sensitivity="high")
    hits = 0
    for i in range(60):
        x = 50 + i * 8
        dets = p.process(with_bird(sky(i // 10), x, 260))
        if i > 10 and any(abs(d.center[0] - x) < 25 and abs(d.center[1] - 260) < 25 for d in dets):
            hits += 1
        # the drifting soft cloud must never be reported
        assert not any(d.bbox[2] - d.bbox[0] > 120 for d in dets)
    assert hits >= 40


def test_tracker_needs_persistence():
    t = PersistenceTracker(persist_frames=3)
    box = (10, 10, 20, 20)
    assert t.update([(box, (15, 15))]) == []
    assert t.update([(box, (17, 15))]) == []
    assert len(t.update([(box, (19, 15))])) == 1
    # a one-frame flicker elsewhere is not confirmed
    assert all(c[1] != (300, 300) for c in t.update([(box, (21, 15)), (box, (300, 300))]))


def test_bad_mode():
    with pytest.raises(ValueError):
        Pipeline("nope")
