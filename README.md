# Sky Detector — Aerial Object Detection & Classification

Detect and classify flying objects (birds, drones, planes, kites, etc.) using a live camera feed or saved images. Built on YOLOv8 for fast, real-time detection.

---

## Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

This installs:
- **ultralytics** — YOLOv8 model framework
- **opencv-python** — image/video processing
- **numpy** / **Pillow** — array and image utilities

The YOLOv8 model weights (~6 MB for nano) download automatically on first run.

### 2. Analyze a saved image

```bash
python classify.py photo_of_sky.jpg
```

Options:
```bash
python classify.py photo.jpg --aerial-only      # only show birds/planes/kites
python classify.py photo.jpg --save              # save annotated image to output/
python classify.py ./photos/                     # batch process a whole folder
python classify.py photo.jpg --model yolov8s.pt  # use a larger, more accurate model
python classify.py photo.jpg --confidence 0.5    # raise the confidence threshold
python classify.py photo.jpg --log               # save detection log to logs/
```

### 3. Live camera detection

```bash
python live_feed.py
```

Options:
```bash
python live_feed.py --source 1              # use camera index 1
python live_feed.py --source video.mp4      # analyze a video file
python live_feed.py --source rtsp://...     # RTSP stream (IP cameras)
python live_feed.py --model yolov8s.pt      # more accurate model
python live_feed.py --resolution 1920x1080  # set camera resolution
python live_feed.py --aerial-only           # start in aerial-only mode
```

**Live controls:**
| Key     | Action                   |
|---------|--------------------------|
| `q`     | Quit                     |
| `a`     | Toggle aerial-only mode  |
| `s`     | Save screenshot + log    |
| `SPACE` | Pause / resume           |

---

## Project Structure

```
sky-detector/
├── detector.py         # Core detection engine (SkyDetector class)
├── classify.py         # CLI: analyze saved images/folders
├── live_feed.py        # CLI: real-time camera detection
├── utils.py            # Drawing, annotation, logging helpers
├── requirements.txt    # Python dependencies
└── README.md           # This file
```

---

## How It Works

1. **Frame capture** — grabs frames from camera, video, or image files
2. **YOLO detection** — each frame passes through YOLOv8 in a single forward pass, producing bounding boxes + class labels + confidence scores
3. **Aerial filtering** — filters results to sky-relevant classes (bird, airplane, kite) and labels them accordingly
4. **Annotation** — draws labeled bounding boxes on the frame with color-coded overlays

The pre-trained COCO model recognizes birds, airplanes, and kites out of the box. Drone detection requires fine-tuning with custom training data (see Roadmap below).

---

## Model Options

| Model        | Speed   | Accuracy | Size  | Best for               |
|-------------|---------|----------|-------|------------------------|
| `yolov8n.pt` | Fastest | Good     | ~6 MB | Raspberry Pi, real-time|
| `yolov8s.pt` | Fast    | Better   | ~22 MB| Laptop, balanced       |
| `yolov8m.pt` | Medium  | High     | ~50 MB| Desktop, quality       |
| `yolov8l.pt` | Slower  | Higher   | ~84 MB| GPU, high accuracy     |
| `yolov8x.pt` | Slowest | Best     | ~131 MB| GPU, maximum accuracy |

---

## Roadmap

- [ ] **Custom drone detection** — fine-tune with labeled drone image dataset
- [ ] **Helicopter class** — add helicopter recognition via custom training
- [ ] **Alert system** — trigger notifications when drones are detected
- [ ] **Object tracking** — track objects across frames (not just per-frame detection)
- [ ] **Distance estimation** — estimate object distance using size heuristics
- [ ] **Web dashboard** — browser-based monitoring interface
- [ ] **Raspberry Pi optimization** — TensorRT/ONNX export for edge deployment

---

## License

MIT
