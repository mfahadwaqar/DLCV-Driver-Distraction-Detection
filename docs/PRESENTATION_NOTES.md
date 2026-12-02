# Presentation notes (Thu 3 Dec 2026)

Deck: https://claude.ai/artifact/DXDRPLkc3S9RaEWhsuHtBB (17 slides). Assumes about 12 minutes plus questions. Cut slides 8-9 first if short on time.

## The one-sentence story

"A camera watches the driver and raises an alert for drowsiness (eyes closed, yawning) and distraction (phone, drinking, looking away). It works well on the camera views it was trained on, and I tested it only on drivers it never saw."

## Before you walk in (checklist)

1. Fresh terminal: `.\.venv\Scripts\python.exe -m streamlit run app/main.py`. Open http://localhost:8501.
2. Run ONE sample end to end (Yawning - Driver B) so models are warm. Then refresh.
3. Laptop plugged in, notifications off, browser zoom 100%, full screen.
4. Backup: screen-record a full demo run (Win+Alt+R) and keep the slide deck open offline (export PDF).
5. Have `demo_samples/extra/` ready in a folder in case the professor wants "something else".

## Talk track, slide by slide

| # | Slide | Say (about) | Time |
| --- | --- | --- | --- |
| 1 | Cover | Name, course, one line on what the system does. | 0:20 |
| 2 | Question | Why: drowsy and distracted driving cause crashes. Can a cheap camera plus deep learning catch both, on drivers it has not seen? | 0:45 |
| 3 | Scope | What is in: drowsiness + distraction, one driver-facing camera, runs on a laptop. What is out: truck cabs, night/IR, multiple camera angles. | 0:45 |
| 4 | Pipeline | Walk left to right: face landmarks (eyes, mouth, head angle), eye model, yawn model, distraction model, object detector, then fusion and persistence so one bad frame does not alarm. Two outputs, not one combined model. | 1:30 |
| 5 | Protocol | Held-out drivers only. Rules tuned on one driver, scored on two others. Say this clearly: it is the defence against "you trained on that person". | 1:00 |
| 6 | Drowsy | Unseen drivers macro-F1 0.883 vs 0.768 rule baseline. Yawn on YawDD 0.912, 24 of 28 events, 0 false alerts/h. Event recall 62%, so about 1 in 3 missed: say it. | 1:15 |
| 7 | Distraction | Original State Farm model 0.044 on DMD drivers, fine-tuned 0.56. State Farm test 0.789 macro-F1. Be honest: drinking and passenger have little data. | 1:15 |
| 8 | Camera | Central finding: on other camera angles (3MDAD) macro-F1 is about 0.18. The model learned views, not "distraction". | 1:00 |
| 9 | Robust | Fine under dark, low-res, grayscale. Fails under heavy blur, noise, 90 degree rotation. No quality gate yet. | 0:45 |
| 10 | App | Show the screenshot: video, status line, two tiles, "What happened". Explain tiles in plain words. | 0:45 |
| 11-12 | Results from different people | Five drivers (A to E), three datasets, all held out. Point at the expected alert. | 1:00 |
| 13 | Demo plan | Say what you will run and what to expect BEFORE running. | 0:20 |
| LIVE | Demo | See below. | 2:00 |
| 14 | Limits | Camera view, 62% recall, blur/rotation, small data, no truck cab. | 0:45 |
| 15 | Trust | What the numbers support and what they do not. | 0:30 |
| 16 | Close | Take-away plus next steps (more camera angles, quality gate, more drivers). | 0:30 |
| 17 | Questions | | |

## Live demo script (2 minutes, pick 3)

Open app. Say: "Each clip is from a driver the model never saw."

1. **Yawning - Driver C, glasses** (YawDD). Click Choose, Analyze. While it runs: "face landmarks plus a yawn model plus persistence". Result: Drowsiness tile shows Yawning, "What happened" gives the time. Distraction tile says Not assessed: "this camera was not in the distraction training, so it says so instead of guessing."
2. **Phone call - Driver B** (DMD). Result: Distraction = Phone use with a confidence score.
3. **Looking away - Driver A** (DMD). Head-angle rule, no score: "from head angle".
4. Optional: **Drinking - Driver E** photo on the Photos tab, shows the side view and "No face found" for drowsiness: "no face, so no guess".

How to read a result (30-second explanation if asked): the banner is the overall answer. Distraction tile = what the driver is doing. Drowsiness tile = awake or eyes closed/yawning. Confidence = model probability, not a guarantee. "Attentive/Awake, no alert" = nothing to report.

If a run is slow: keep talking over the processing window; do not click anything. If the app hangs: switch to the backup recording without comment.

## Likely questions and answers

- **"Did you train on this person?"** No. Every demo clip is from a driver held out of training: DMD drivers gA/5 and gB/6 (gA/1 was only for tuning), YawDD test drivers, State Farm test drivers. Five different people across three datasets.
- **"What if I upload a random internet clip?"** Drowsiness uses the face, so it should transfer if the face is visible and the camera is frontal and not heavily blurred. Distraction may be unreliable on an unfamiliar camera angle, and the app says so ("unfamiliar view"). If no face is found, it says "No face found". Offer to run it live and read the result honestly.
- **"What is 'Other object'?"** A catch-all class that never raises an alert. The app shows it as Attentive.
- **"Is it one model?"** No. Eye model, yawn model, distraction classifier and object detector feed a fusion step, which gives two outputs: Distraction and Drowsiness.
- **"Why only 62% event recall?"** Thresholds were tuned on one driver; they transfer imperfectly. Unseen-driver numbers are the honest ones, not the tuning-driver numbers.
- **"Why is 3MDAD so bad?"** Different camera positions. The model learned the trained views. More angles in training is the fix; it is the main future work.
- **"Are your demo clips cherry-picked?"** Yes, curated: only clips with the expected alert and no stray alerts were kept, and some candidates were rejected (e.g. texting). The unfiltered numbers are on slides 6-8 and in `docs/FINAL_RESULTS.md`. Say it before they ask.
- **"Real time?"** Runs on a laptop, offline; processing a short clip takes tens of seconds, not frame-by-frame live. Do not claim live camera unless you tested it.
- **"Eyes closed only for driver A?"** Eyes-closed clips for driver B raised extra looking-away alerts, so they were left out of the clean set.
- **"Privacy?"** Runs locally on this computer, nothing uploaded.

## Delivery pointers

- Open with the question, not the architecture. Spend the most time on slides 5, 8 and the demo.
- Say the weaknesses yourself (62% recall, camera limit, blur). It reads as rigour, not failure.
- Name numbers once, slowly: 0.883, 0.912, 0.56, about 0.18.
- Point at the screen during the demo (tiles, the time in "What happened").
- Do not apologise for slow processing. Say what the model is doing.
- Practise the demo twice aloud with a timer. Aim to finish 1 minute under the limit.
