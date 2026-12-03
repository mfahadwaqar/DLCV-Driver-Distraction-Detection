"""Add clean demo clips from other drivers to demo_samples/ without rebuilding it.

python scripts/add_demo_variety.py            # DMD gB/6 plus extra YawDD drivers
Runs each candidate through the real pipeline and keeps only clean results (the expected alert and nothing else).
"""

import json
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.build_demo_samples import (  # noqa: E402
    CONFIG, FINAL_MODEL, OUT, cut_video, dmd_events, fold_dir, verify_video,
)
from src.eval.system_tests import yawdd_recordings  # noqa: E402

DMD_SPECS = [
    ("dmd_phone_call", "Phone call while driving", "Cell Phone Usage", "distraction",
     {"driver_actions/phonecall_right", "driver_actions/phonecall_left"}, 5.0, 6, 30),
    ("dmd_looking_away", "Looking away from the road", "Gaze off road", "distraction",
     {"gaze_on_road/not_looking_road"}, 3.0, 6, 24),
    ("dmd_yawn", "Yawning at the wheel", "Yawning", "drowsiness",
     {"yawning/Yawning without hand", "yawning/Yawning with hand"}, 3.0, 6, 24),
    ("dmd_eyes_closed", "Eyes closed", "Eyes closed", "drowsiness", {"eyes_state/close"}, 1.2, 8, 20),
]


AWAY_SHORT = [("dmd_looking_away", "Looking away from the road", "Gaze off road", "distraction",
               {"gaze_on_road/not_looking_road"}, 1.5, 4, 20)]


def main():
    from src.pipeline.cli import analyze
    from src.pipeline.observe import RealBackend

    drivers = {"gB/6"}
    manifest_path = OUT / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    have = {e["id"] for e in manifest}
    backends = {}

    def backend(model):
        if model not in backends:
            backends[model] = RealBackend(ROOT, {**CONFIG, "distraction_model_dir": model}, "video")
        return backends[model]

    def keep(entry, src):
        shutil.copy(src, OUT / entry["file"])
        manifest.append(entry)
        manifest_path.write_text(json.dumps(manifest, indent=2))
        print("KEEP", entry["id"], "->", entry["observed"], flush=True)

    for sid, title, expect, kind, labels, min_s, pad, length in (AWAY_SHORT if "away" in sys.argv else [] if "yawdd" in sys.argv else DMD_SPECS):
        kept = 0
        for n, (rec, iv) in enumerate(dmd_events(kind, drivers, labels, min_s)[:8]):
            if kept:
                break
            cid = f"{sid}_b{n + 1}"
            with tempfile.TemporaryDirectory() as tmp:
                dst = Path(tmp) / "clip.mp4"
                start = max(0.0, iv.start_s - pad)
                if not cut_video(rec.video, start, length, dst):
                    continue
                model = fold_dir(rec.driver) if rec.kind == "distraction" else FINAL_MODEL
                res = analyze(dst, Path(tmp) / "run", {**CONFIG, "distraction_model_dir": model}, backend=backend(model))
                ok, labs = verify_video({"expect_alert": expect}, res)
                text = ", ".join(sorted(set(labs))) or "no alerts"
                if not ok:
                    print("DROP", cid, text, flush=True)
                    continue
                kept += 1
                keep({"id": cid, "file": f"videos/{cid}.mp4", "kind": "video", "category": "works", "title": title,
                      "description": f"A second driver (DMD {rec.driver}). Expect a {expect} alert.",
                      "source": f"DMD {rec.driver} session {rec.session}, {start:.0f}-{start + length:.0f} s",
                      "held_out": "Held-out driver: the distraction model used here never trained on them.",
                      "model": model, "expected": expect, "observed": text}, dst)

    if "away" in sys.argv:
        for b in backends.values():
            b.close()
        print("done", len(manifest))
        return
    recs = yawdd_recordings()
    names = [r for r in sorted(recs) if r.endswith("-Yawning") and not r.split("/")[-1].startswith("12-")]
    kept = 0
    for rec in names:
        if kept >= 2:
            break
        cid = f"yawdd_yawn_{rec.split('/')[-1].split('-')[0]}"
        with tempfile.TemporaryDirectory() as tmp:
            dst = Path(tmp) / "clip.mp4"
            if not cut_video(recs[rec]["video"], 0, 40, dst):
                continue
            res = analyze(dst, Path(tmp) / "run", {**CONFIG, "distraction_model_dir": FINAL_MODEL}, backend=backend(FINAL_MODEL))
            ok, labs = verify_video({"expect_alert": "Yawning"}, res)
            text = ", ".join(sorted(set(labs))) or "no alerts"
            if not ok:
                print("DROP", cid, text, flush=True)
                continue
            kept += 1
            keep({"id": cid, "file": f"videos/{cid}.mp4", "kind": "video", "category": "works",
                  "title": "Yawning, another driver", "description": "A different person on a mirror-mounted camera. Expect a Yawning alert.",
                  "source": f"YawDD {rec}", "held_out": "A held-out YawDD driver group, never used for training.",
                  "model": FINAL_MODEL, "expected": "Yawning", "observed": text}, dst)
    for b in backends.values():
        b.close()
    print("done", len(manifest))


if __name__ == "__main__":
    main()
