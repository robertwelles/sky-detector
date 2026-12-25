"""Camera geometry, size measurement, alerts and the command line."""

import csv
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import cv2
import numpy as np
import pytest

from scenes import H, W, Scene
from skydetector import CameraView, Tracker
from skydetector.alerts import Alerter
from skydetector.camera import CameraMotion, apparent_size
from skydetector.cli import main

BIRD = [((60, 60), (4, 0.5))]


@pytest.mark.parametrize("trees", [True, False])
def test_camera_motion_is_measured(trees):
    scene, camera = Scene([], (3, -1), trees), CameraMotion()
    for i in range(12):
        m = camera.update(cv2.cvtColor(scene.frame(i), cv2.COLOR_BGR2GRAY))
        if i:
            assert camera.reliable
            assert m[:, :2] @ [W / 2, H / 2] + m[:, 2] - [W / 2, H / 2] == pytest.approx([-3, 1], abs=0.4)
    assert camera.moving


def test_blank_sky_gives_no_motion():
    camera, gray = CameraMotion(), np.full((H, W), 180, np.uint8)
    camera.update(gray)
    assert np.allclose(camera.update(gray), [[1, 0, 0], [0, 1, 0]])
    assert not camera.reliable


def test_direction():
    view = CameraView(hfov=90)
    assert view.direction((320, 180), (360, 640)) == pytest.approx((0, 0))
    assert view.direction((640, 180), (360, 640))[0] == pytest.approx(45)
    up = CameraView(hfov=90, heading=350, elevation=30)
    assert up.direction((320, 180), (360, 640)) == pytest.approx((350, 30))
    assert 0 < up.direction((600, 180), (360, 640))[0] < 90     # wraps past north


@pytest.mark.parametrize("length", [8, 14, 30])
def test_size_ignores_box_padding(length):
    img = np.full((200, 200), 190, np.uint8)
    cv2.ellipse(img, (100 * 16, 100 * 16), (length * 8, length * 4), 30, 0, 360, 50, -1, cv2.LINE_AA, 4)
    img = cv2.GaussianBlur(img, (3, 3), 0)
    box = (100 - length, 100 - length, 100 + length, 100 + length)
    assert apparent_size(img, box) == pytest.approx(length, abs=2)


def _labelled_track(looks):
    tracker = Tracker()
    for i in range(5):
        track = tracker.update([((50 + i, 50, 60 + i, 60), (55 + i, 55))])[0]
    for look in looks:
        track.vote(*look)
    return tracker


def test_alert_fires_once_when_label_is_settled(tmp_path):
    frame = np.zeros((H, W, 3), np.uint8)
    alerter = Alerter(["drone"], tmp_path)
    assert alerter.update(_labelled_track([("drone", 0.9)] * 2).tracks, frame) == []
    assert alerter.update(_labelled_track([("bird", 0.9)] * 5).tracks, frame) == []
    drone = _labelled_track([("drone", 0.9)] * 3).tracks
    assert len(alerter.update(drone, frame)) == 1
    assert alerter.update(drone, frame) == []
    event = json.loads((tmp_path / "events.jsonl").read_text())
    assert event["label"] == "drone" and (tmp_path / event["snapshot"]).exists()


def test_webhook(tmp_path):
    received, done = [], threading.Event()

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            received.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            self.send_response(200)
            self.end_headers()
            done.set()

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        alerter = Alerter(["drone"], tmp_path, webhook=f"http://127.0.0.1:{server.server_port}/")
        alerter.update(_labelled_track([("drone", 0.9)] * 3).tracks, np.zeros((H, W, 3), np.uint8))
        assert done.wait(5) and received[0]["label"] == "drone"
    finally:
        server.shutdown()


def test_cli_writes_everything(tmp_path):
    clip, scene = str(tmp_path / "clip.mp4"), Scene(BIRD, (2, 0))
    writer = cv2.VideoWriter(clip, cv2.VideoWriter_fourcc(*"mp4v"), 30, (W, H))
    for i in range(45):
        writer.write(scene.frame(i))
    writer.release()
    main(["video", clip, "--no-display", "--quiet", "--log", str(tmp_path / "log.csv"),
          "--tracks", str(tmp_path / "tracks.csv"), "--save", str(tmp_path / "out.mp4"),
          "--alert", "any", "--alert-dir", str(tmp_path / "alerts"),
          "--hfov", "60", "--object-size", "0.5"])
    tracks = list(csv.DictReader(open(tmp_path / "tracks.csv")))
    assert len(tracks) == 1
    # 4 px/frame at 30 fps, relative to the sky even though the camera pans at 2
    assert float(tracks[0]["speed_px_s"]) == pytest.approx(121, rel=0.1)
    # 0.5 m across 18 px at 60 degrees over 640 px is 15.4 m
    assert float(tracks[0]["distance_m"]) == pytest.approx(15.4, rel=0.2)
    assert len((tmp_path / "alerts" / "events.jsonl").read_text().splitlines()) == 1
    assert all(r["track_id"] for r in csv.DictReader(open(tmp_path / "log.csv")))
    assert cv2.VideoCapture(str(tmp_path / "out.mp4")).get(cv2.CAP_PROP_FRAME_COUNT) == 45


def test_label_alert_needs_a_model():
    with pytest.raises(SystemExit):
        main(["video", "x.mp4", "--alert", "drone"])
