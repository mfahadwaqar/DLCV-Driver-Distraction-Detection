"""Tune rule thresholds on the DEV split only, by replaying cached observations.

python -m src.eval.tune_dev            (needs the cache written by src.eval.dmd_run --split dev)
Never reads the test split.
"""

import itertools
import json
from pathlib import Path

from src.eval.dmd_run import ROOT, evaluate

CACHE = ROOT / "results/final_eval/cache/dev_2fps_face"


def score(config, stream, method):
    report = evaluate("dev", config, CACHE, distraction_view="face")
    return report["streams"][stream][method]["frames"]["macro_f1"] or 0.0


def with_rules(base, baseline=0, **rules):
    return {**base, "pose_baseline_seconds": baseline, "rules": {**base["rules"], **rules}}


def main():
    base = json.loads((ROOT / "configs/final_pipeline.json").read_text())
    base["inference_fps"] = 2.0
    best = {}
    gaze = []
    for yaw, persist, baseline in itertools.product((12, 15, 18, 22, 26), (0.0, 0.5), (0, 30)):
        cfg = with_rules(base, baseline, yaw=float(yaw), persist_seconds=persist)
        gaze.append((score(cfg, "gaze", "b1"), yaw, persist, baseline))
    gaze.sort(reverse=True)
    print("gaze top:", gaze[:5])
    best["yaw"], best["persist_seconds"] = float(gaze[0][1]), gaze[0][2]
    best["baseline"] = gaze[0][3]
    drowsy = []
    for ear, mar, pitch, perclos in itertools.product(
        (0.15, 0.18, 0.2, 0.22, 0.25, 0.28),
        (0.3, 0.4, 0.5, 0.6),
        (20.0, 30.0),
        (0.4, 0.7, 1.0),  # 1.0 effectively switches the PERCLOS rule off
    ):
        cfg = with_rules(base, ear=ear, mar=mar, pitch=pitch, perclos=perclos, **best)
        drowsy.append((score(cfg, "drowsiness", "b1"), ear, mar, pitch, perclos))
    drowsy.sort(reverse=True)
    print("drowsiness B1 top:", drowsy[:5])
    best.update(ear=drowsy[0][1], mar=drowsy[0][2], pitch=drowsy[0][3], perclos=drowsy[0][4])
    print("BEST", json.dumps(best))
    (Path(ROOT) / "results/final_eval/tuned_rules_dev.json").write_text(json.dumps(best, indent=2))


if __name__ == "__main__":
    main()
