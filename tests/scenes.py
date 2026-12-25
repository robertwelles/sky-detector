"""Synthetic sky scenes with known object positions."""

import cv2
import numpy as np

W, H = 640, 360


class Scene:
    """
    A window looking at a larger world of sky, soft clouds and (optionally) a treeline.
    pan: camera movement in px/frame. Objects are (start_xy, velocity_xy) in window
    coordinates at frame 0, moving relative to the world.
    """

    def __init__(self, objects, pan=(0, 0), trees=True, clouds=6, noise=2.0, size=(9, 4), seed=0):
        self.rng = np.random.default_rng(seed)
        self.objects = objects
        self.pan = np.float64(pan)
        self.noise = noise
        self.size = size
        ww, wh = W * 4, H * 3
        g = np.linspace(205, 160, wh, dtype=np.float32)[:, None].repeat(ww, 1)
        cloud = np.zeros((wh, ww), np.float32)
        for _ in range(clouds * 6):
            c = int(self.rng.integers(0, ww)), int(self.rng.integers(0, wh))
            axes = int(self.rng.integers(40, 160)), int(self.rng.integers(15, 50))
            cv2.ellipse(cloud, c, axes, 0, 0, 360, float(self.rng.uniform(0.3, 1)), -1)
        cloud = cv2.GaussianBlur(cloud, (0, 0), 12)
        world = g * (1 - 0.35 * cloud) + 250 * 0.35 * cloud
        if trees:
            top = (H + int(0.8 * H) + 25 * np.sin(np.arange(ww) / 60) + self.rng.integers(0, 12, ww)).astype(int)
            texture = cv2.GaussianBlur(self.rng.uniform(20, 110, (wh, ww)).astype(np.float32), (0, 0), 1.5)
            below = np.arange(wh)[:, None] >= top[None]
            world[below] = texture[below]
        self.world = np.dstack([world + 20, world, world - 25]).clip(0, 255).astype(np.uint8)
        self.origin = np.float64([W * 1.5, H])

    def positions(self, i):
        """Object centres in window pixels at frame i."""
        return [tuple(np.float64(p) + i * (np.float64(v) - self.pan)) for p, v in self.objects]

    def frame(self, i):
        x, y = self.origin + i * self.pan
        img = cv2.getRectSubPix(self.world, (W, H), (float(x + (W - 1) / 2), float(y + (H - 1) / 2)))
        for px, py in self.positions(i):
            cv2.ellipse(img, (round(px * 16), round(py * 16)), (self.size[0] * 16, self.size[1] * 16),
                        0, 0, 360, (45, 45, 45), -1, cv2.LINE_AA, 4)
        img = cv2.GaussianBlur(img, (3, 3), 0)
        noise = self.rng.normal(0, self.noise, (H, W, 1))
        return (img + noise).clip(0, 255).astype(np.uint8)


def score(pipeline, scene, frames, start=15, tolerance=20):
    """Run a pipeline over a scene. Returns recall, precision and the IDs seen per object."""
    hit = total = false = 0
    ids = [set() for _ in scene.objects]
    for i in range(frames):
        dets = pipeline.process(scene.frame(i))
        if i < start:
            continue
        truth = scene.positions(i)
        matched = set()
        for k, (x, y) in enumerate(truth):
            if not (0 <= x < W and 0 <= y < H):
                continue
            total += 1
            near = [j for j, d in enumerate(dets)
                    if abs(d.center[0] - x) < tolerance and abs(d.center[1] - y) < tolerance]
            if near:
                hit += 1
                matched.update(near)
                ids[k].add(getattr(dets[near[0]], "track_id", None))
        false += len(dets) - len(matched)
    return hit / max(total, 1), hit / max(hit + false, 1), ids
