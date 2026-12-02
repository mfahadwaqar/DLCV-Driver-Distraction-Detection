"""Build demo_samples/: held-out clips and photos that were run through the real pipeline.

python scripts/build_demo_samples.py
Every candidate is cut/copied, run through the pipeline, and kept only if it shows the
expected result. A few clips where the model is known to fail are kept on purpose and
labelled as limits. Writes demo_samples/manifest.json and demo_samples/README.md.
"""

import csv
import json
import shutil
import sys
import tempfile
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.eval.dmd_events import load_intervals  # noqa: E402
from src.eval.dmd_run import discover  # noqa: E402
from src.eval.system_tests import yawdd_recordings  # noqa: E402

OUT = ROOT / "demo_samples"
CONFIG = json.loads((ROOT / "configs/final_pipeline.json").read_text())
FINAL_MODEL = CONFIG["distraction_model_dir"]
T23 = sorted((ROOT / "results/testing").glob("t2t3_*"))[-1]
SF_NAMES = {0: "Safe driving", 1: "Cell Phone Usage", 2: "Eating or drinking", 3: "Other object", 5: "Talking to passenger"}


def fold_dir(driver):
    return f"results/dmd_kaggle/dmd_finetune/sf50_{driver.replace('/', '-')}/model"


def cut_video(src, start_s, length_s, dst, width=960):
    cap = cv2.VideoCapture(str(src))
    fps = cap.get(cv2.CAP_PROP_FPS) or 29.97
    for _ in range(int(start_s * fps)):
        cap.grab()
    writer = None
    for _ in range(int(length_s * fps)):
        ok, frame = cap.read()
        if not ok:
            break
        h = round(frame.shape[0] * width / frame.shape[1])
        frame = cv2.resize(frame, (width, h))
        if writer is None:
            writer = cv2.VideoWriter(str(dst), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, h))
        writer.write(frame)
    cap.release()
    if writer is not None:
        writer.release()
    return writer is not None


def dmd_events(kind, drivers, raw_labels, min_s):
    """All matching intervals on held-out DMD drivers: (recording, interval)."""
    out = []
    for rec in discover("test", kinds=(kind,), distraction_view="face"):
        if rec.driver not in drivers:
            continue
        for iv in load_intervals(rec.annotation):
            if iv.label in raw_labels and iv.end_s - iv.start_s >= min_s:
                out.append((rec, iv))
    return out


def dmd_candidates():
    """(id, title, description, driver, expected alert, recording, interval, pad, length)"""
    specs = [
        ("dmd_phone_call", "Phone call while driving", "The driver takes a phone call. Expect a Cell Phone Usage alert.",
         "distraction", {"gA/5", "gB/6"}, {"driver_actions/phonecall_right", "driver_actions/phonecall_left"}, 5.0, "Cell Phone Usage", 6, 30),
        ("dmd_texting", "Texting while driving", "The driver texts on a phone. Expect a Cell Phone Usage alert.",
         "distraction", {"gA/5", "gB/6"}, {"driver_actions/texting_right", "driver_actions/texting_left"}, 5.0, "Cell Phone Usage", 6, 30),
        ("dmd_drinking", "Drinking while driving", "The driver drinks from a bottle. Expect an Eating or drinking alert.",
         "distraction", {"gA/5", "gB/6"}, {"driver_actions/drinking"}, 5.0, "Eating or drinking", 6, 30),
        ("dmd_looking_away", "Looking away from the road", "The driver turns their head away. Expect a Gaze off road alert (head turn).",
         "distraction", {"gA/5", "gB/6"}, {"gaze_on_road/not_looking_road"}, 3.0, "Gaze off road", 6, 24),
        ("dmd_yawn", "Yawning at the wheel", "The driver yawns. Expect a Yawning alert.",
         "drowsiness", {"gA/5", "gB/6"}, {"yawning/Yawning without hand", "yawning/Yawning with hand"}, 3.0, "Yawning", 6, 24),
        ("dmd_eyes_closed", "Eyes closed", "The driver closes their eyes for a moment. Expect an Eyes closed alert.",
         "drowsiness", {"gA/5", "gB/6"}, {"eyes_state/close"}, 1.2, "Eyes closed", 8, 20),
    ]
    out = []
    for sid, title, desc, kind, drivers, labels, min_s, expect, pad, length in specs:
        for n, (rec, iv) in enumerate(dmd_events(kind, drivers, labels, min_s)[:6]):
            out.append({"id": f"{sid}_{n + 1}", "base": sid, "title": title, "desc": desc, "rec": rec, "iv": iv,
                        "expect_alert": expect, "pad": pad, "length": length})
    return out


def yawdd_candidates():
    recs = yawdd_recordings()
    out = []
    for kind, base, title, desc in (
        ("Yawning", "yawdd_yawn", "Yawning, a different camera", "A mirror-mounted camera and a driver the yawn model never saw. Expect a Yawning alert."),
        ("Talking", "yawdd_talking", "Talking is not yawning", "The driver talks. Expect no Yawning alert."),
        ("Normal", "yawdd_normal", "Normal driving, different camera", "The driver just drives. Expect no alerts."),
    ):
        names = [r for r in sorted(recs) if r.endswith("-" + kind)]
        for n, rec in enumerate(names[:4]):
            out.append({"id": f"{base}_{n + 1}", "base": base, "title": title, "desc": desc, "video": recs[rec]["video"],
                        "recording": rec, "expect_alert": "Yawning" if kind == "Yawning" else None,
                        "forbid_alert": None if kind == "Yawning" else "any"})
    return out


def photo_candidates():
    out = []
    for key, base, title, desc, expected in (
        (1, "sf_phone", "Phone use (side view photo)", "A State Farm test photo from a driver never trained on. Expect Cell Phone Usage.", "Cell Phone Usage"),
        (2, "sf_drinking", "Drinking (side view photo)", "A State Farm test photo. Expect Eating or drinking.", "Eating or drinking"),
        (3, "sf_other", "Other object (side view photo)", "A State Farm test photo, adjusting the radio or similar. Expect Other object.", "Other object"),
        (0, "sf_safe", "Safe driving (side view photo)", "A State Farm test photo. Expect Safe driving.", "Safe driving"),
    ):
        rows = [r for r in csv.DictReader((T23 / "state_farm_finetuned/predictions.csv").open())
                if int(r["label"]) == key and int(r["prediction"]) == key]
        step = max(1, len(rows) // 4)
        for n, r in enumerate(rows[::step][:4]):
            out.append({"id": f"{base}_{n + 1}", "base": base, "title": title, "desc": desc,
                        "photo": ROOT / "data/state_farm/prepared" / r["path"], "expect_label": expected})
    return out


def limit_candidates():
    out = []
    rows = list(csv.DictReader((T23 / "3mdad_finetuned/predictions.csv").open()))
    for cam, base, title in (("RGB2", "limit_front", "Other camera (frontal-oblique)"), ("RGB1", "limit_side", "Other camera (side and wide)")):
        wrong = [r for r in rows if f"-{cam}" in r["path"] or f"/{cam}/" in r["path"]]
        wrong = [r for r in wrong if r["label"] != r["prediction"] and int(r["label"]) in (1, 2)]
        step = max(1, len(wrong) // 3)
        for n, r in enumerate(wrong[::step][:3]):
            out.append({"id": f"{base}_{n + 1}", "base": base, "title": title,
                        "desc": "A 3MDAD test photo from a camera angle the model was not trained on. The label is expected to be wrong.",
                        "photo": ROOT / "data/3mdad/source" / r["path"], "true": SF_NAMES[int(r["label"])]})
    return out


# ------------------------------------------------------------------ run + verify


def verify_video(sample, result):
    alerts = result.summary["alerts"]
    labels = [a["label"] for a in alerts]
    if sample.get("expect_alert"):
        # Clean only: the expected alert and nothing else (no stray extra alerts).
        return sample["expect_alert"] in labels and set(labels) <= {sample["expect_alert"]}, labels
    if sample.get("forbid_alert") == "any":
        return not alerts, labels
    return True, labels


def verify_photo(sample, result):
    got = result.rows[0]["distraction"]["label"]
    return got == sample["expect_label"], got


def main():
    from src.pipeline.cli import analyze
    from src.pipeline.observe import RealBackend

    if OUT.exists():
        shutil.rmtree(OUT)
    for sub in ("videos", "photos", "limits"):
        (OUT / sub).mkdir(parents=True)
    backends = {}

    def backend(mode, model):
        key = (mode, model)
        if key not in backends:
            cfg = {**CONFIG, "distraction_model_dir": model}
            backends[key] = RealBackend(ROOT, cfg, mode)
        return backends[key]

    manifest, kept_base = [], {}
    candidates = ([("video", c) for c in dmd_candidates()] + [("yawdd", c) for c in yawdd_candidates()]
                  + [("photo", c) for c in photo_candidates()])
    if "--include-limits" in sys.argv:  # photos from cameras the model was not trained on
        candidates += [("limit", c) for c in limit_candidates()]
    for kind, c in candidates:
        base = c["base"]
        if kind != "limit" and kept_base.get(base, 0) >= (2 if kind == "photo" else 1):
            continue
        if kind == "limit" and kept_base.get(base, 0) >= 2:
            continue
        with tempfile.TemporaryDirectory() as tmp:
            run_cfg = dict(CONFIG)
            if kind in ("video", "yawdd"):
                dst = Path(tmp) / "clip.mp4"
                if kind == "video":
                    rec, iv = c["rec"], c["iv"]
                    start = max(0.0, iv.start_s - c["pad"])
                    ok = cut_video(rec.video, start, c["length"], dst)
                    model = fold_dir(rec.driver) if rec.kind == "distraction" else FINAL_MODEL
                    source = f"DMD {rec.driver} session {rec.session}, {start:.0f}-{start + c['length']:.0f} s"
                    held = (f"Driver {rec.driver} was held out of the distraction model used here (leave-one-driver-out)."
                            if rec.kind == "distraction" else "The eye and yawn models never trained on DMD.")
                else:
                    ok = cut_video(c["video"], 0, 40, dst)
                    model, source = FINAL_MODEL, f"YawDD {c['recording']}"
                    held = "A held-out YawDD driver group, never used for training."
                if not ok:
                    continue
                res = analyze(dst, Path(tmp) / "run", {**run_cfg, "distraction_model_dir": model},
                              backend=backend("video", model))
                passed, observed = verify_video(c, res)
                observed_text = ", ".join(sorted(set(observed))) or "no alerts"
                if not passed:
                    print("DROP", c["id"], "observed:", observed_text, flush=True)
                    continue
                target = OUT / "videos" / f"{c['id']}.mp4"
                shutil.copy(dst, target)
                entry = {"id": c["id"], "file": f"videos/{c['id']}.mp4", "kind": "video", "category": "works",
                         "title": c["title"], "description": c["desc"], "source": source, "held_out": held,
                         "model": model, "expected": c.get("expect_alert") or "no alert",
                         "observed": observed_text}
            else:
                src = c["photo"]
                model = FINAL_MODEL
                ext = src.suffix
                dst = Path(tmp) / f"photo{ext}"
                shutil.copy(src, dst)
                res = analyze(dst, Path(tmp) / "run", {**run_cfg, "distraction_model_dir": model},
                              backend=backend("image", model))
                got = res.rows[0]["distraction"]["label"]
                if kind == "photo":
                    if got != c["expect_label"]:
                        print("DROP", c["id"], "got", got, flush=True)
                        continue
                    category, folder = "works", "photos"
                    expected, held = c["expect_label"], "State Farm test driver; the final model never saw the test drivers."
                    source = f"State Farm test photo {src.name}"
                else:
                    if got == c["true"]:
                        print("DROP (model was right)", c["id"], flush=True)
                        continue
                    category, folder = "limit", "limits"
                    expected, held = f"True action: {c['true']}", "3MDAD test driver; the model never trained on 3MDAD."
                    source = f"3MDAD test photo {src.name}"
                target = OUT / folder / f"{c['id']}{ext}"
                shutil.copy(src, target)
                entry = {"id": c["id"], "file": f"{folder}/{c['id']}{ext}", "kind": "photo", "category": category,
                         "title": c["title"], "description": c["desc"], "source": source, "held_out": held,
                         "model": model, "expected": expected, "observed": got}
        kept_base[base] = kept_base.get(base, 0) + 1
        manifest.append(entry)
        print("KEEP", entry["id"], "->", entry["observed"], flush=True)
    for b in backends.values():
        b.close()
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"{len(manifest)} samples kept")
    from scripts.write_demo_readme import main as write_readme

    write_readme()
    from scripts.make_demo_thumbnails import main as make_thumbs

    make_thumbs()


if __name__ == "__main__":
    main()
