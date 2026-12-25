[![tests](../../actions/workflows/tests.yml/badge.svg)](../../actions/workflows/tests.yml)

# Sky Detector

Find birds, drones and aircraft in video, even when they are only a few pixels wide.

![Motion only vs motion → contrast vs contrast only, on a flock of birds](docs/demo.gif)

*Same clip, three modes. Plain motion detection (left) also fires on drifting cloud.
The contrast test (middle, right) keeps only the birds.*

Off-the-shelf object detectors struggle with sky footage: a distant bird or drone
is a 10-pixel smudge, and clouds, branches and compression noise all move.
Sky Detector finds candidates with cheap classic vision first and only then asks
a neural network what they are:

```
frame ──► 1. motion (MOG2)  ──► 2. closed-loop contrast test ──► 3. YOLOv8 on a crop (optional)
          anything moving        solid, sharp-edged outline?       bird / airplane / drone
```

1. **Motion.** Flags every region that moves on its own, with a fixed or a moving camera. Catches tiny objects, plus a lot of clutter.
2. **Contrast.** Inside each region, look for an edge contour that is *closed* (circularity),
   *solid* (area vs convex hull) and *sharp* (brightness step across the edge).
   Birds and drones pass. Soft cloud edges and thin swaying branches don't.
3. **Classification.** A padded crop around each survivor goes to YOLOv8: either stock COCO
   (bird, airplane, kite) or a drone-specific model.

A tracker then gives each object an ID and a flight path, combines several YOLO looks
into one label, and can raise an alert with a direction and a rough distance.

![The four stages on one frame](docs/pipeline_stages.png)

*One frame, zoomed in on the flock. Motion finds 21 regions, including patches of
moving cloud. After the contrast test, the 11 birds remain.*

### The contrast test

![A bird passes the contrast test and a moving cloud edge fails it](docs/contrast_test.png)

A bird a few pixels wide still has a closed, solid outline with a clear brightness
step across it. A moving cloud edge is a soft gradient: Canny finds no outline in it,
so the motion region is dropped before YOLO ever sees it.

How it got here, through six versions: [docs/HISTORY.md](docs/HISTORY.md).

### Moving cameras

![A panning camera before and after aligning frames](docs/moving_camera.png)

*Synthetic test scene, camera panning at 4 px per frame. The top-left bird flies with the
camera, so it never moves in the picture.*

A background model learns one brightness per pixel, so it breaks when the camera pans or
follows something. Sky Detector measures how the background shifted since the last frame
(corner features if there are trees or buildings, a least-squares fit on the clouds if
not), lines up earlier frames with the current one, and flags what still differs. It
switches between the two methods by itself; `--camera fixed` or `--camera moving` forces one.

`motion-contrast` mode on the synthetic scenes, three birds, 60 frames. Recall is the share
of birds found, precision the share of detections that are birds:

| Scene | 1.0 recall / precision | 2.0 recall / precision |
|---|---|---|
| Fixed camera | 1.00 / 1.00 | 1.00 / 1.00 |
| Slow drift, 0.4 px/frame | 1.00 / 0.39 | 1.00 / 1.00 |
| Following a bird, trees in view | 0.67 / 0.31 | 1.00 / 0.99 |
| Following a bird, clouds only | 0.67 / 0.71 | 1.00 / 1.00 |
| Fast pan, 8 px/frame | 1.00 / 0.39 | 1.00 / 0.94 |

These are generated scenes ([tests/scenes.py](tests/scenes.py)), so they show that the
method works, not how accurate it is on real footage.

### How the modes compare

![Objects reported per frame by three modes on the bird clip](docs/mode_comparison.png)

This chart is from version 1.0. Plain motion detection overcounts by up to 3x while the
cloud drifts, and contrast-only holds steady at the true count on open sky. The motion-based
modes lose birds after about 4 s, once the camera follows the flock; the frame alignment
above was added for that case.

## Quick start

```bash
pip install -r requirements.txt

# webcam, default pipeline
python -m skydetector video

# a video file, label each object with the drone model, save the result
python -m skydetector video clip.mp4 --classify drone --save out.mp4

# watch a camera and alert once per drone, with direction and rough distance
python -m skydetector video 0 --classify drone --alert drone --hfov 60 --heading 270 --tilt 20

# run the drone model on whole frames (good for close drones)
python -m skydetector video clip.mp4 --mode yolo --model drone

# photos or a folder of photos with stock YOLOv8
python -m skydetector image photos/ --aerial-only --save-dir output/
```

The drone model (~130 MB) downloads to `weights/` the first time it is used.
Stock YOLOv8 weights download automatically through Ultralytics.

## Modes

| `--mode` | Pipeline | Best for |
|---|---|---|
| `motion-contrast` (default) | motion → contrast test | Trees, buildings or ground in frame |
| `contrast` | contrast test on the whole frame | Open sky |
| `hybrid` | contrast objects, plus motion regions that persist for `--persist-frames` frames | Very distant objects on open sky |
| `motion` | motion only | Debugging, comparison |
| `yolo` | YOLO on the whole frame (`--model coco\|drone\|path.pt`) | Large or close objects |

Any mode except `yolo` can add `--classify coco|drone|path.pt`.

## Tracks, alerts and distance

- **Tracks.** Each object keeps its ID through short gaps and when two pass close to each
  other. Speed and path are relative to the background, not the picture. `--tracks out.csv` writes one
  row per object: label, first and last time, travel, speed, size and direction.
- **Labels.** YOLO looks at each track a few times, then every 15 frames. The label is the one
  with the most support, and its confidence drops for looks that said something else.
- **Alerts.** `--alert drone` fires once per object, after at least 3 looks agree.
  `--alert any` needs no model and fires for anything that crosses the sky. Events go to
  `alerts/events.jsonl` with a snapshot, and to `--webhook URL` as JSON if given.
- **Direction and distance.** With the camera's field of view (`--hfov`), each object gets a
  bearing and elevation. Distance comes from apparent size and an assumed real size (drone
  0.35 m, bird 0.6 m, airplane 35 m, or `--object-size`). It is only as good as that
  assumption: a bird half the assumed size reads as twice as far away.

## Useful options

| Option | |
|---|---|
| `--sensitivity low\|medium\|high\|ultra` | Motion threshold and minimum size (default `high`) |
| `--min-circularity`, `--min-solidity`, `--min-steepness` | Contrast test thresholds |
| `--resize 960` | Processing width. Smaller is faster |
| `--start`, `--duration` | Process part of a file, in seconds |
| `--camera auto\|fixed\|moving` | How to detect motion (default `auto`) |
| `--save out.mp4`, `--log out.csv` | Annotated video, one CSV row per detection |
| `--tracks out.csv` | One CSV row per object |
| `--no-display` | Headless, for servers or batch runs |

Keys while the window is open: `q` quit, `space` pause, `s` screenshot,
`m` show the motion mask, `d` debug text, `+`/`-` sensitivity.

## Use it from Python

```python
import cv2
from skydetector import Pipeline
from skydetector.models import YoloModel

pipe = Pipeline("motion-contrast", classifier=YoloModel("drone"))
cap = cv2.VideoCapture("clip.mp4")
while True:
    ok, frame = cap.read()
    if not ok:
        break
    for det in pipe.process(frame):
        print(det.track_id, det.bbox, det.score, det.label, det.label_conf)
    for track in pipe.tracks:
        print(track.id, track.pos, track.speed, track.path)
```

## Project layout

```
skydetector/
  camera.py      camera movement, pixel to angle and distance
  motion.py      stage 1: MOG2 or aligned frame differencing, sensitivity presets
  contrast.py    stage 2: closed-loop contrast test (whole frame or one region)
  models.py      stage 3: YOLOv8 wrappers, drone model download
  tracking.py    Kalman tracker: IDs, flight paths, label votes
  alerts.py      one event per object: JSON lines, snapshot, webhook
  pipeline.py    the five modes
  draw.py        annotation
  cli.py         python -m skydetector
experiments/     sky colour model and filters from v2/v3, kept for reference
tests/           synthetic-scene tests (pytest)
```

## Roadmap

- [x] Drone detection (pre-trained YOLOv8x drone model, on full frames or crops)
- [x] Work against trees and buildings, not just open sky (motion → contrast)
- [x] Headless runs with CSV logs and saved video
- [x] Track IDs and flight paths in every mode
- [x] Moving cameras
- [x] Alerts when a drone is confirmed
- [x] Distance estimate from apparent size
- [ ] Measure accuracy on labelled real footage
- [ ] Helicopter class
- [ ] ONNX / TensorRT export for a Raspberry Pi or Jetson

## Credits

- **Drone model:** [Drone-Detection-YOLOv8x](https://github.com/doguilmak/Drone-Detection-YOLOv8x)
  by doguilmak (MIT licence), weights from
  [Hugging Face](https://huggingface.co/doguilmak/Drone-Detection-YOLOv8x).
  I did not train it; this project uses it as a detector and crop classifier.
- **YOLOv8:** [Ultralytics](https://github.com/ultralytics/ultralytics) (AGPL-3.0).
- **Demo footage:** [Pexels video 20540161](https://www.pexels.com/video/20540161/), Pexels licence.

## Licence

AGPL-3.0, to match Ultralytics, which this project imports. See [LICENSE](LICENSE).
