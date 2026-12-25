"""
Command line interface.

    python -m skydetector video SOURCE [options]   camera index, file or RTSP URL
    python -m skydetector image PATH [PATH ...]    images or folders
"""

import argparse
import csv
import sys
import time
from collections import Counter
from pathlib import Path

import cv2

from .alerts import Alerter
from .camera import CameraView
from .contrast import ContrastThresholds
from .draw import draw_detections, draw_panel, draw_paths, overlay_mask, timestamp
from .motion import SENSITIVITY_PRESETS
from .pipeline import CAMERA_MODES, MODES, Pipeline, resize_to_width

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}

KEYS_HELP = "[q] quit  [space] pause  [s] screenshot  [m] mask  [d] debug  [+/-] sensitivity"


# Typical real sizes in metres (wingspan, or motor-to-motor for drones), for distance estimates.
REAL_SIZES = {"drone": 0.35, "bird": 0.6, "airplane/jet": 35.0}


def _source(value: str):
    return int(value) if value.isdigit() else value


def _load_model(name, confidence, aerial_only=False):
    from .models import YoloModel
    print(f"Loading YOLO model: {name}")
    return YoloModel(name, confidence, aerial_only)


def _describe(track, view, frame_shape, object_size):
    """Direction, and distance if the real size is known or can be guessed from the label."""
    if view is None:
        return {}
    bearing, elevation = view.direction(track.pos, frame_shape)
    out = {"bearing_deg": round(bearing, 2), "elevation_deg": round(elevation, 2)}
    real = object_size or REAL_SIZES.get(track.label)
    if real and track.size:
        out["distance_m"] = float(f"{view.distance(track.size, real, frame_shape[1]):.2g}")
    return out


def _write_tracks(path, rows):
    with open(path, "w", newline="") as f:
        out = csv.writer(f)
        out.writerow(["track_id", "label", "label_conf", "first_s", "last_s", "sightings", "travel_px",
                      "speed_px_s", "size_px", "bearing_deg", "elevation_deg", "distance_m"])
        out.writerows(rows[k] for k in sorted(rows))


def run_video(args):
    if args.alert and "any" not in args.alert and not args.classify and args.mode != "yolo":
        sys.exit("--alert LABEL needs --classify MODEL (or --mode yolo). Use --alert any to alert without a model.")
    view = CameraView(args.hfov, args.heading, args.tilt) if args.hfov else None
    alerter = Alerter(args.alert, args.alert_dir, args.alert_confidence, args.webhook) if args.alert else None
    thresholds = None
    if any(v is not None for v in (args.min_circularity, args.min_solidity, args.min_steepness)):
        base = ContrastThresholds(0.1, 0.25, 3.0) if args.mode == "motion-contrast" else ContrastThresholds()
        thresholds = ContrastThresholds(
            args.min_circularity if args.min_circularity is not None else base.min_circularity,
            args.min_solidity if args.min_solidity is not None else base.min_solidity,
            args.min_steepness if args.min_steepness is not None else base.min_steepness,
        )
    pipeline = Pipeline(
        mode=args.mode,
        sensitivity=args.sensitivity,
        thresholds=thresholds,
        classifier=_load_model(args.classify, args.confidence) if args.classify else None,
        detector_model=_load_model(args.model, args.confidence, args.aerial_only) if args.mode == "yolo" else None,
        persist_frames=args.persist_frames,
        camera=args.camera,
    )

    cap = cv2.VideoCapture(_source(args.source))
    if not cap.isOpened():
        sys.exit(f"Could not open {args.source!r}")
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30
    if args.start:
        cap.set(cv2.CAP_PROP_POS_MSEC, args.start * 1000)
    last_frame = int((args.start + args.duration) * src_fps) if args.duration else None

    writer = None
    log = log_file = None
    track_rows = {}
    if args.log:
        log_file = open(args.log, "w", newline="")
        log = csv.writer(log_file)
        log.writerow(["frame", "time_s", "x1", "y1", "x2", "y2", "score", "source", "label", "label_conf", "track_id"])

    print(f"Sky Detector | mode={args.mode} sensitivity={args.sensitivity} "
          f"classify={args.classify or 'off'}")
    if not args.no_display:
        print(KEYS_HELP)

    show_mask, debug, paused = args.show_mask, args.debug, False
    fps, n_fps, t_fps, frame_idx, shots = 0.0, 0, time.time(), 0, 0
    annotated = None
    try:
        while True:
            if not paused:
                ok, frame = cap.read()
                # Cameras and streams don't report a position, so count frames instead.
                pos = max(int(cap.get(cv2.CAP_PROP_POS_FRAMES)), frame_idx + 1)
                if not ok or (last_frame and pos > last_frame):
                    break
                frame_idx += 1
                if args.skip_frames and frame_idx % (args.skip_frames + 1):
                    continue
                frame = resize_to_width(frame, args.resize)
                dets = pipeline.process(frame)

                time_s = round(pos / src_fps, 3)
                for t in pipeline.tracks:
                    if args.tracks and not t.misses:
                        where = _describe(t, view, frame.shape, args.object_size)
                        first = time_s - (t.last_frame - t.first_frame) * (args.skip_frames + 1) / src_fps
                        track_rows[t.id] = [
                            t.id, t.label or "", round(t.label_conf, 3), round(first, 3), time_s, t.hits,
                            round(t.displacement, 1), round(t.speed * src_fps / (args.skip_frames + 1), 1),
                            round(t.size, 1) if t.size else "",
                            *(where.get(k, "") for k in ("bearing_deg", "elevation_deg", "distance_m"))]
                if alerter:
                    info = lambda t: {"time_s": time_s, **_describe(t, view, frame.shape, args.object_size)}
                    for e in alerter.update(pipeline.tracks, frame, info):
                        extra = "".join(f" {k.split('_')[0]}={e[k]}" for k in
                                        ("bearing_deg", "elevation_deg", "distance_m") if k in e)
                        print(f"ALERT {time_s:.1f}s track #{e['track']} {e['label'] or 'object'}{extra}")

                annotated = frame
                if show_mask:
                    mask = pipeline.motion.last_mask if args.mode != "contrast" else pipeline.contrast.last_edges
                    annotated = overlay_mask(annotated, mask)
                annotated = draw_detections(annotated, dets, debug)
                if not args.no_paths:
                    draw_paths(annotated, pipeline.tracks)
                s = pipeline.stats
                lines = [f"FPS {fps:.1f}", f"Mode {args.mode}", f"Candidates {s.candidates}",
                         f"Objects {s.kept}", f"Tracks {len(pipeline.tracks)}",
                         f"Camera {'moving' if pipeline.camera_moving else 'fixed'}", f"Sensitivity {pipeline.sensitivity}", timestamp()]
                annotated = draw_panel(annotated, lines if not args.minimal_panel else lines[1:4])

                n_fps += 1
                if time.time() - t_fps >= 1:
                    fps, n_fps, t_fps = n_fps / (time.time() - t_fps), 0, time.time()

                for d in dets:
                    if log:
                        log.writerow([pos, time_s, *d.bbox, round(d.score, 3),
                                      d.source, d.label or "", round(d.label_conf, 3), d.track_id])
                    elif not args.quiet:
                        tag = f"{d.label.upper()} {d.label_conf:.0%}" if d.label else "OBJECT"
                        print(f"  frame {pos}: #{d.track_id} [{tag}] at {d.center} score={d.score:.2f}")

                if args.save:
                    if writer is None:
                        h, w = annotated.shape[:2]
                        writer = cv2.VideoWriter(args.save, cv2.VideoWriter_fourcc(*"mp4v"),
                                                 src_fps / (args.skip_frames + 1), (w, h))
                    writer.write(annotated)

            if args.no_display:
                continue
            cv2.imshow("Sky Detector", annotated)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            elif key == ord(" "):
                paused = not paused
            elif key == ord("m"):
                show_mask = not show_mask
            elif key == ord("d"):
                debug = not debug
            elif key == ord("s"):
                shots += 1
                name = f"screenshot_{shots:03d}.jpg"
                cv2.imwrite(name, annotated)
                print(f"  saved {name}")
            elif key in (ord("+"), ord("=")):
                pipeline.step_sensitivity(+1)
            elif key == ord("-"):
                pipeline.step_sensitivity(-1)
    except KeyboardInterrupt:
        pass
    finally:
        cap.release()
        if log_file:
            log_file.close()
        if args.tracks:
            _write_tracks(args.tracks, track_rows)
            print(f"Saved {len(track_rows)} tracks to {args.tracks}")
        if writer:
            writer.release()
            print(f"Saved {args.save}")
        if not args.no_display:
            cv2.destroyAllWindows()


def run_images(args):
    model = _load_model(args.model, args.confidence, args.aerial_only)
    paths = []
    for p in map(Path, args.paths):
        paths += sorted(f for f in p.iterdir() if f.suffix.lower() in IMAGE_EXTS) if p.is_dir() else [p]

    from .pipeline import Detection, _center
    totals = Counter()
    out_dir = Path(args.save_dir) if args.save_dir else None
    if out_dir:
        out_dir.mkdir(parents=True, exist_ok=True)
    for path in paths:
        frame = cv2.imread(str(path))
        if frame is None:
            print(f"{path}: could not read")
            continue
        found = model.detect(frame)
        totals.update(d.label for d in found)
        print(f"{path}: {len(found)} object(s)")
        for d in found:
            print(f"  {d.label:<14} {d.confidence:6.1%}  {d.bbox}")
        if out_dir:
            dets = [Detection(d.bbox, _center(d.bbox), d.confidence, "yolo", None, d.label, d.confidence)
                    for d in found]
            cv2.imwrite(str(out_dir / f"{path.stem}_detected{path.suffix}"), draw_detections(frame, dets))
    if len(paths) > 1:
        print("Totals:", ", ".join(f"{k} x{v}" for k, v in totals.most_common()) or "none")


def main(argv=None):
    p = argparse.ArgumentParser(prog="skydetector", description="Detect birds, drones and aircraft in the sky.")
    sub = p.add_subparsers(dest="command", required=True)

    v = sub.add_parser("video", help="process a camera, video file or stream")
    v.add_argument("source", nargs="?", default="0", help="camera index, video file or RTSP URL (default 0)")
    v.add_argument("--mode", choices=MODES, default="motion-contrast")
    v.add_argument("--classify", metavar="MODEL",
                   help="label detections with YOLO: coco, drone, or a .pt path")
    v.add_argument("--model", default="drone", help="full-frame model for --mode yolo (default drone)")
    v.add_argument("--confidence", type=float, default=0.25)
    v.add_argument("--aerial-only", action="store_true", help="--mode yolo: keep only sky classes")
    v.add_argument("--sensitivity", choices=list(SENSITIVITY_PRESETS), default="high")
    v.add_argument("--persist-frames", type=int, default=3, help="frames an object must be seen in to confirm its track")
    v.add_argument("--camera", choices=CAMERA_MODES, default="auto",
                   help="is the camera fixed or moving (default: work it out)")
    v.add_argument("--min-circularity", type=float)
    v.add_argument("--min-solidity", type=float)
    v.add_argument("--min-steepness", type=float)
    v.add_argument("--resize", type=int, default=960, help="process at this width (default 960)")
    v.add_argument("--skip-frames", type=int, default=0, help="process 1 frame in N+1")
    v.add_argument("--start", type=float, default=0, help="start at this many seconds")
    v.add_argument("--duration", type=float, help="stop after this many seconds")
    v.add_argument("--save", metavar="OUT.mp4", help="write the annotated video")
    v.add_argument("--log", metavar="OUT.csv", help="write every detection to a CSV")
    v.add_argument("--tracks", metavar="OUT.csv", help="write one summary row per confirmed track")
    v.add_argument("--no-paths", action="store_true", help="don't draw flight paths")

    a = v.add_argument_group("alerts")
    a.add_argument("--alert", metavar="LABELS", type=lambda v: v.split(","),
                   help="alert once per object with one of these labels (drone,bird,airplane), or 'any'")
    a.add_argument("--alert-dir", default="alerts", help="folder for events.jsonl and snapshots")
    a.add_argument("--alert-confidence", type=float, default=0.4)
    a.add_argument("--webhook", metavar="URL", help="POST each alert to this URL as JSON")

    g = v.add_argument_group("direction and distance")
    g.add_argument("--hfov", type=float, metavar="DEG", help="camera's horizontal field of view")
    g.add_argument("--heading", type=float, metavar="DEG", help="compass direction the camera points at")
    g.add_argument("--tilt", type=float, default=0, metavar="DEG", help="camera angle above the horizon")
    g.add_argument("--object-size", type=float, metavar="M",
                   help="real size in metres (default: typical size for the label)")

    v.add_argument("--show-mask", action="store_true", help="tint the motion (or edge) mask")
    v.add_argument("--debug", action="store_true")
    v.add_argument("--minimal-panel", action="store_true", help=argparse.SUPPRESS)
    v.add_argument("--no-display", action="store_true", help="run without a window")
    v.add_argument("--quiet", action="store_true", help="don't print each detection")
    v.set_defaults(func=run_video)

    i = sub.add_parser("image", help="run YOLO on images or folders of images")
    i.add_argument("paths", nargs="+")
    i.add_argument("--model", default="coco", help="coco, drone, or a .pt path (default coco)")
    i.add_argument("--confidence", type=float, default=0.35)
    i.add_argument("--aerial-only", action="store_true", help="keep only bird/airplane/kite/drone")
    i.add_argument("--save-dir", help="write annotated copies here")
    i.set_defaults(func=run_images)

    args = p.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
