# Local web app

Runs entirely on this computer (it listens on `localhost` only; nothing is uploaded anywhere).

```powershell
cd path\to\Driver-Drowsiness-Detection
.\.venv\Scripts\python.exe -m streamlit run app/main.py
```

Open http://localhost:8501 if it does not open by itself. Stop it with Ctrl+C in the terminal.
The first run after starting loads the models (about 15 s); after that each run starts immediately.
Restart the app after changing any code in `src/`.

## Pages

| Page | What it does |
| --- | --- |
| **Analyze a clip** | Upload an image or video (jpg, png, bmp, webp, mp4, avi, mov, mkv) or pick a bundled demo clip. Shows the annotated result, labels with model scores, alerts, timeline, summary, speed and the limits box. Downloads: summary, alert log, annotated file. |
| **Labeled test clips** | DMD and YawDD recordings with ground-truth labels. Runs the pipeline on the first N seconds and scores it: macro-F1, accuracy, per-class F1, confusion matrix, events caught, time to alert, false alerts per hour, with baselines next to the full pipeline. For distraction clips it uses the fold model that was not trained on that driver. |
| **Results and limits** | The saved T1 to T5 results, the full written results and the test log. |

## Reading the numbers
- Scores are the models' probabilities, not a promise of correctness.
- "Gaze off road" is a rule on head angle, so it shows no model score.
- Accuracy appears only for labeled clips. An uploaded clip has no ground truth, so no accuracy is claimed for it.
- Labeled clips are short windows, so their numbers are small-sample; use the Results page for the full ones.

Speed: about real time on this CPU (a 60 s clip took 45 s). Every run is saved under `results/app_runs/`.
