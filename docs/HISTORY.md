# How the pipeline got here

v0 to v6 were built over one week in May 2026, 2.0 in December. Each version answered a problem the previous
one ran into. The commits before "Restructure into a package" are the original
scripts, one per version.

| Version | Approach | What went wrong |
|---|---|---|
| v0 | Stock YOLOv8 (COCO) on the whole frame. | Birds 10 px wide are invisible to YOLO at full-frame scale, and COCO has no drone class. |
| v1 | Motion detection (MOG2) first, then YOLO on a padded crop around each moving region. | Finds tiny objects, but clouds drifting and branches swaying are motion too. |
| v2 | Sky colour anomaly: learn sky colours (k-means, built-in sky profiles), flag anything that isn't sky. | Bright cloud edges and haze are "not sky" too. |
| v3 | Motion plus a hand-tuned filter (darkness, sharpness, compactness, aspect). | Weights that worked on one clip broke on the next. |
| v4 | Closed-loop contrast: Canny edges, keep contours that are closed (circularity), solid (solidity) and sharp (inside/outside brightness step). | Works on open sky. Trees and buildings also have sharp closed edges. |
| v5 | v4 for near objects, plus motion regions that persist for N frames for far ones. | Good on sky, still noisy over ground clutter. |
| v6 | Motion first, then the contrast test only inside each moving region, then optional YOLO. | Current default (`--mode motion-contrast`). |
| drone | A YOLOv8x model fine-tuned on drones, run on full frames or on v6 crops. | Pre-trained by doguilmak (see README credits). |
| 2.0 | Line up earlier frames with the current one when the camera moves, and track every object. | Fixes the motion modes losing birds while the camera follows them. Slow, very distant objects can still be missed during a pan. |

All of v1, v4, v5 and v6 survive as `--mode` options, so they can be compared on
the same footage.

`docs/moving_camera.png` is a synthetic scene from `tests/scenes.py`. The other README
figures are made with version 1.0 of the pipeline on the demo clip:
`docs/demo.gif`, `docs/pipeline_stages.png`, `docs/contrast_test.png` and
`docs/mode_comparison.png`.
