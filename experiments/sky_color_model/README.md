# Sky colour model (v2 and v3 experiments)

These were tried and dropped in favour of the contrast approach. They are kept
because the ideas are useful elsewhere, not because they are part of the main
pipeline.

| File | Idea | Why it was dropped |
|---|---|---|
| `train_sky.py` | Learn what "sky" looks like: k-means colour clusters (HSV mean and spread) from video or photos, plus built-in profiles for clear, overcast, dawn, golden hour and storm skies. Saves `sky_model.pkl`. | Sunlit cloud edges and haze overlap real objects in colour space. |
| `sky_anomaly.py` | Anything whose colour isn't sky is an object. Uses the trained model or samples the top of the frame. | Same overlap: too many false positives on cloud. |
| `smart_filter.py` | Score motion regions by darkness, edge sharpness, compactness and aspect ratio. | Hand-tuned weights broke on every new clip. The edge sharpness idea became the steepness test in `skydetector/contrast.py`. |

```bash
python experiments/sky_color_model/train_sky.py --builtin --source clip.mp4
```
