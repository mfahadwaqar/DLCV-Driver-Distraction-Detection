# Final results (frozen 14 Nov 2026)

Pipeline: MediaPipe face landmarks (EAR, MAR, head pitch/yaw) + frozen specialists
(eye state EfficientNet, yawning EfficientNet, distraction ResNet18) + YOLO11s object
boxes -> distraction fusion -> persistence alerts. One command:
`python -m src.pipeline.cli --source <image-or-video>` (see "Running the demo").

All numbers below come from public DMD recordings of three drivers (gA/1, gA/5, gB/6),
frontal "face" camera, sampled at 2 frames/s on CPU. DMD is car-cab footage, not truck-cab.

## How the evaluation is split (what counts as honest)

| Piece | Chosen / tuned on | Reported on |
| --- | --- | --- |
| Rule thresholds (EAR, MAR, pitch, yaw, persistence), drowsiness evidence mode, yawn confidence | driver gA/1 only | **gA/5 + gB/6 (never used for any choice)** |
| Distraction fusion thresholds | driver gA/1 held-out fold only | gA/5, gB/6 |
| Distraction network | fine-tuned on two DMD drivers + State Farm replay; last epoch kept, no selection | the third driver (leave-one-driver-out) |
| Eye / yawn networks | Codex's earlier training on RT-BENE / YawDD (unchanged) | DMD (never trained on) |

## Drowsiness (eyes closed / yawning), frontal camera

| Driver group | Method | Macro-F1 | Event recall | Median time to alert | False alerts / h |
| --- | --- | ---: | ---: | ---: | ---: |
| Dev gA/1 (tuned here) | B1 EAR/MAR rules | 0.724 | 0.80 | 1.2 s | 19.6 |
| Dev gA/1 (tuned here) | **Proposed** | **0.840** | 1.00 | 1.2 s | 19.6 |
| **Unseen gA/5 + gB/6** | B1 EAR/MAR rules | 0.768 | 0.38 | 1.7 s | 10.0 |
| **Unseen gA/5 + gB/6** | **Proposed** | **0.788** | 0.46 | 2.3 s | 10.0 |

Proposed = trained eye/yawn models OR the landmark rule. On unseen drivers the gain over
the rule baseline is small (+0.02 macro-F1) and event recall is only 46%: the thresholds
tuned on one driver transfer imperfectly. Head nodding has no DMD ground truth, so it is
implemented (pitch relative to a rolling baseline) but not scored.

## Gaze off road (head orientation)

Head-yaw rule, unseen gA/5 + gB/6: macro-F1 **0.544** (accuracy 0.79); dev gA/1 0.624.
This measures head turn, not eye gaze.

## Distraction (phone / drinking / passenger / other / safe)

| Model | Held-out driver | Macro-F1 |
| --- | --- | ---: |
| Original State Farm ResNet18 (no DMD training) | unseen gA/5 + gB/6 | **0.044** |
| Fine-tuned ResNet18, plain (B2) | gA/1, gA/5, gB/6 | 0.573, 0.586, 0.521 (mean **0.560**) |
| Fine-tuned + fusion (proposed) | gA/1, gA/5, gB/6 | 0.543, 0.563, 0.521 (mean **0.543**) |

Alerts (phone, drinking, passenger only; "Other object" is shown, never alerted):

| Held-out driver | Method | Event recall | False alerts / h |
| --- | --- | ---: | ---: |
| gA/1 (dev) | plain / proposed | 0.47 / 0.35 | 9.6 / 0.0 |
| gA/5 | plain / proposed | 0.60 / 0.60 | 5.0 / 0.0 |
| gB/6 | plain / proposed | 0.42 / 0.33 | 36.4 / 18.2 |

**Honest reading.** Fine-tuning on the target camera turned a useless classifier (0.04) into
a moderate one (about 0.55). The fusion layer (object boxes, second-person rule) does
**not** improve macro-F1 over the plain fine-tuned network (0.543 vs 0.560); it lowers false
alerts, at some cost in recall. The proposal's success criterion (beat both baselines on
macro-F1) is therefore met for drowsiness and against the original distraction model, but
not against a distraction baseline fine-tuned the same way.

## Cost

CPU (no GPU), per processed sample: p50 110-115 ms, p95 170-210 ms, whole pipeline including
landmarks, three classifiers and YOLO. About 9 samples/s; the demo samples at 5 per second.

## What does not work / limits

- Distraction accuracy is about 0.55 macro-F1 even after fine-tuning. Drinking and passenger have only
  about 15-80 training frames per driver; per-class F1 is poor for passenger (about 0.0-0.2).
- Three drivers, one car and one camera set-up: nothing here shows truck-cab or other-camera performance.
  The original State Farm model remains selectable (`--distraction-model original`) for State Farm-style
  side-view photos; the default model is tuned for the frontal dashcam.
- Fine-tuning costs State Farm accuracy (validation macro-F1 0.85 -> about 0.75).
- Glasses/low-light robustness (E3) and an augmentation ablation (E2) were not run.
- Head yaw/pitch are head orientation, not eye gaze. A mirror check cannot be told from a side glance.
- Several quantities rest on very few events (for example 13-17 events per group); treat differences of a few points as noise.
- Rule thresholds were tuned on one driver, so the unseen-driver event recall (0.46) is the number to quote, not the dev number.

## Reproduce

```powershell
.\.venv\Scripts\python.exe -m src.eval.final_report        # recompute the tables from cached outputs
.\.venv\Scripts\python.exe -m src.pipeline.cli --source path\to\clip.mp4
```
Raw outputs: `results/final_eval/final_tables.{md,json}`; Kaggle fold reports:
`results/dmd_kaggle/dmd_finetune/*/report.json`.
