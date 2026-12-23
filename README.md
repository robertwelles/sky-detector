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

1. **Motion.** A background model flags every moving region. Catches tiny objects, plus a lot of clutter.
2. **Contrast.** Inside each region, look for an edge contour that is *closed* (circularity),
   *solid* (area vs convex hull) and *sharp* (brightness step across the edge).
   Birds and drones pass. Soft cloud edges and thin swaying branches don't.
3. **Classification.** A padded crop around each survivor goes to YOLOv8: either stock COCO
   (bird, airplane, kite) or a drone-specific model.

![The four stages on one frame](docs/pipeline_stages.png)

*One frame, zoomed in on the flock. Motion finds 21 regions, including patches of
moving cloud. After the contrast test, the 11 birds remain.*

### The contrast test

![A bird passes the contrast test and a moving cloud edge fails it](docs/contrast_test.png)

A bird a few pixels wide still has a closed, solid outline with a clear brightness
step across it. A moving cloud edge is a soft gradient: Canny finds no outline in it,
so the motion region is dropped before YOLO ever sees it.

How it got here, through six versions: [docs/HISTORY.md](docs/HISTORY.md).

### How the modes compare

![Objects reported per frame by three modes on the bird clip](docs/mode_comparison.png)

On this clip, plain motion detection overcounts by up to 3x while the cloud drifts.
Contrast-only holds steady at the true count on open sky. The motion-based modes
lose birds after about 4 s, once the camera follows the flock and the birds stop
moving relative to the frame. That trade-off is why the mode is a flag: use
`contrast` for open sky or a tracking camera, and `motion-contrast` when trees or
buildings are in view.

## Quick start

```bash
pip install -r requirements.txt

# webcam, default pipeline
python -m skydetector video

# a video file, label each object with the drone model, save the result
python -m skydetector video clip.mp4 --classify drone --save out.mp4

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
| `contrast` | contrast test on the whole frame | Open sky, also with a moving camera |
| `hybrid` | contrast objects, plus motion regions that persist `--persist-frames` frames | Very distant objects on open sky |
| `motion` | motion only | Debugging, comparison |
| `yolo` | YOLO on the whole frame (`--model coco\|drone\|path.pt`) | Large or close objects |

Any mode except `yolo` can add `--classify coco|drone|path.pt`.

## Useful options

| Option | |
|---|---|
| `--sensitivity low\|medium\|high\|ultra` | Motion threshold and minimum size (default `high`) |
| `--min-circularity`, `--min-solidity`, `--min-steepness` | Contrast test thresholds |
| `--resize 960` | Processing width. Smaller is faster |
| `--start`, `--duration` | Process part of a file, in seconds |
| `--save out.mp4`, `--log out.csv` | Annotated video, one CSV row per detection |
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
        print(det.bbox, det.score, det.label, det.label_conf)
```

## Project layout

```
skydetector/
  motion.py      stage 1: MOG2 / frame differencing, sensitivity presets
  contrast.py    stage 2: closed-loop contrast test (whole frame or one region)
  models.py      stage 3: YOLOv8 wrappers, drone model download
  tracking.py    persistence tracker used by hybrid mode
  pipeline.py    the five modes
  draw.py        annotation
  cli.py         python -m skydetector
experiments/     sky colour model and filters from v2/v3, kept for reference
tests/           synthetic-scene tests (pytest)
```

## Roadmap

- [x] Drone detection (pre-trained YOLOv8x drone model, on full frames or crops)
- [x] Work against trees and buildings, not just open sky (motion → contrast)
- [x] Basic tracking across frames (persistence tracker in `hybrid` mode)
- [x] Headless runs with CSV logs and saved video
- [ ] Track IDs and flight paths in every mode
- [ ] Helicopter class
- [ ] Alerts when a drone is confirmed
- [ ] Distance estimate from apparent size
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

## Author

[robertwelles](https://github.com/robertwelles)
