"""Synthetic-scene tests: a dark 'bird' crossing a sky gradient with soft 'clouds'."""

import cv2
import numpy as np
import pytest

from scenes import Scene, score
from skydetector import ContrastDetector, Pipeline, Tracker, validate_region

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


BIRDS = [((60, 60), (4, 0.5)), ((500, 120), (-3, 0.8)), ((300, 230), (2, -0.8))]


@pytest.mark.parametrize("trees", [True, False])
@pytest.mark.parametrize("mode", ["motion-contrast", "hybrid"])
@pytest.mark.parametrize("pan", [(0.4, 0), (4, 0.5)])    # (4, 0.5) keeps the first bird still in frame
def test_moving_camera(mode, pan, trees):
    recall, precision, ids = score(Pipeline(mode), Scene(BIRDS, pan, trees), 50)
    assert recall >= 0.95 and precision >= 0.95
    assert all(len(i) == 1 for i in ids)      # nobody changes ID


def test_switches_back_when_camera_stops():
    pan, still = Scene(BIRDS, (4, 0)), Scene(BIRDS, (0, 0))
    p = Pipeline("motion-contrast")
    for i in range(20):
        p.process(pan.frame(i))
    assert p.camera_moving
    for i in range(45):
        dets = p.process(still.frame(i))
        if i > 10:     # the jump between scenes has left the comparison window
            assert len(dets) <= 4
    assert not p.camera_moving
    assert len(dets) == 3


def test_tracker_needs_persistence():
    t = Tracker(confirm_frames=3)
    box = (10, 10, 20, 20)
    assert not t.update([(box, (15, 15))])[0].confirmed
    assert not t.update([(box, (17, 15))])[0].confirmed
    assert t.update([(box, (19, 15))])[0].confirmed
    # a one-frame flicker elsewhere is not confirmed
    bird, flicker = t.update([(box, (21, 15)), (box, (300, 300))])
    assert bird.confirmed and not flicker.confirmed


def test_ids_survive_gaps_and_crossing():
    t = Tracker()
    first = {}
    for i in range(60):
        dets = []
        for name, (x, y) in {"a": (100 + 5 * i, 100 + 2 * i), "b": (400 - 5 * i, 104 + 2 * i)}.items():
            if not (name == "a" and 15 <= i < 20):     # "a" vanishes for 5 frames
                dets.append((name, ((x - 5, y - 5, x + 5, y + 5), (x, y))))
        for (name, _), track in zip(dets, t.update([d for _, d in dets])):
            assert first.setdefault(name, track.id) == track.id
    assert first["a"] != first["b"]


def test_label_is_a_vote():
    class Fake:
        looks = 0

        def classify_crop(self, frame, bbox):
            self.looks += 1
            return ("kite", 0.5) if self.looks == 1 else None if self.looks == 2 else ("bird", 0.8)

    fake, p = Fake(), Pipeline("contrast")
    p.classifier = fake
    scene = Scene(BIRDS[:1])
    for i in range(30):
        dets = p.process(scene.frame(i))
    assert dets[0].label == "bird"
    assert 0.4 < dets[0].label_conf < 0.7     # the two bad looks count against it
    assert fake.looks <= 7                    # not once per frame


def test_bad_mode():
    with pytest.raises(ValueError):
        Pipeline("nope")
