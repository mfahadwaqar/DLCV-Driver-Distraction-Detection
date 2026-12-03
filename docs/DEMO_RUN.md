# Running the final demo

From the project folder (PowerShell), with the project's `.venv`:

```powershell
.\.venv\Scripts\python.exe -m src.pipeline.cli --source "path\to\clip.mp4"
.\.venv\Scripts\python.exe -m src.pipeline.cli --source "path\to\photo.jpg"
```

Output goes to `results/final_runs/<name>-<time>/` (or choose `--out folder`; it must be new):

| File | Content |
| --- | --- |
| `annotated.mp4` / `annotated.jpg` | The video or image with face/eye/mouth boxes, object boxes, EAR/MAR/pitch/yaw, the distraction and drowsiness labels, and a red banner while an alert is active |
| `events.jsonl` | Alert start/end log |
| `summary.json` | Label counts per head, alerts with times, latency, limits |
| `predictions.jsonl` | One line per processed sample |

The terminal prints the label counts, each alert with its start and end time, and CPU latency.

## Options

- `--distraction-model dmd` (default): the ResNet18 fine-tuned for a frontal dashcam view.
- `--distraction-model original`: the State Farm model, better for side-view State Farm-style photos.
- `--max-seconds 20`: process only the start of a long video.
- `--config path.json`: the frozen settings are in `configs/final_pipeline.json`.

## What to expect

- Takes about 1 s per second of video plus start-up (about 15 s), on CPU, 5 samples per second.
- No face found: drowsiness is `Unknown`, never `Alert`. Side-view photos usually give `Unknown` drowsiness.
- A label shown with `(uncertain)` is the classifier's guess without object evidence; it does not raise an alert.
- "Other object" is shown but never alerted. "Gaze off road" means the head is turned, not the eyes.

## Ready-made examples

Run on unseen drivers (clips cut from DMD, never used for tuning), in `results/final_demo/`:

- `phone_gA5/annotated.mp4`: phone call; Cell Phone Usage alert about 3 s after it starts.
- `drink_gA5/annotated.mp4`: drinking; Eating or drinking alert.
- `yawn_gB6/annotated.mp4`: yawning; Yawning alert. A few short extra alerts also fire.
- `img_dmd`, `img_sf_orig`, `img_sf_dmd`: single-image runs.

Numbers and limits: [FINAL_RESULTS.md](FINAL_RESULTS.md).
