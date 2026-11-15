"""Write notebooks/final_component_tests.ipynb (T0 integrity + T1 component re-tests).

python scripts/build_final_test_notebook.py
The notebook runs locally in the project .venv kernel; nothing here trains anything.
"""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def cell(kind, text):
    base = {"cell_type": kind, "metadata": {}, "source": text.strip("\n").splitlines(True)}
    if kind == "code":
        base.update(execution_count=None, outputs=[])
    return base


CELLS = [
    cell("markdown", """
# Final component tests: T0 integrity and T1 re-test

Re-checks the three frozen models on the held-out **test** sets they were originally scored on.
Nothing is trained or tuned here. Every number is compared with the documented result, and the
new predictions are compared with the saved predictions row by row.

| Step | What | Data | Time (CPU) |
| --- | --- | --- | --- |
| T0 | Integrity: checkpoint hashes, splits, file presence, pipeline wiring | no inference | about 1 min |
| T1a | Distraction ResNet18 | State Farm test: 4,831 images, 5 drivers | about 3.5 min |
| T1b | Eye state EfficientNet-B0, frozen cutoff | RT-BENE test: 17,005 images, 3 drivers | about 6 min |
| T1c | Yawning EfficientNet-B0 | YawDD test: 2,606 face crops, 14 driver groups | about 1.5 min |

**How to run:** select the project `.venv` Python kernel (not Kaggle). First Run All with
`RUN_T1 = False` (T0 only). If every T0 line says PASS, set `RUN_T1 = True` and Run All.
New results go to `results/testing/final_<timestamp>/`; the original results are never changed.
"""),
    cell("code", """
from pathlib import Path
from datetime import datetime
import csv, hashlib, json, sys

RUN_T1 = False          # first run: False = T0 only. Then set True.
DEVICE = "cpu"

assert not Path("/kaggle/working").is_dir(), "Select the local project .venv kernel, not Kaggle."
REPO = next((p for p in (Path.cwd(), *Path.cwd().parents)
             if (p / "configs/selected_distraction_checkpoint.json").is_file()), None)
assert REPO is not None, "Open this notebook from inside the Driver-Drowsiness-Detection folder."
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
STAMP = datetime.now().strftime("%Y%m%d-%H%M%S")
OUT = REPO / "results/testing" / f"final_{STAMP}"
print("Python:", sys.executable)
print("Project:", REPO)
print("T1 enabled:", RUN_T1, "| results folder:", OUT)
"""),
    cell("markdown", """
## T0. Integrity (no inference)

Checks that each selected checkpoint still matches its recorded SHA-256, that the original splits and
every test file are present, and that the models the demo pipeline loads are the same files.
"""),
    cell("code", """
from src.eval.frozen_distraction import inspect_inputs, read_json, sha256, within

TASKS = {
    "distraction": ("configs/selected_distraction_checkpoint.json", "State Farm", 4831),
    "eye": ("configs/selected_eye_state_checkpoint.json", "RT-BENE", 17005),
    "yawn": ("configs/selected_yawning_checkpoint.json", "YawDD", 2606),
}
results_t0 = []

def check(name, ok, detail=""):
    results_t0.append(ok)
    print(("PASS  " if ok else "FAIL  ") + name + (f"  ({detail})" if detail else ""))

PLANS = {}
for key, (sel_path, dataset, expected_n) in TASKS.items():
    selected = read_json(REPO / sel_path)
    folder = within(REPO, selected["model_dir"])
    check(f"{key}: checkpoint hash matches frozen config",
          sha256(folder / "best.pt") == selected["checkpoint_sha256"], selected["model"])
    plan = inspect_inputs(REPO, REPO / sel_path)
    PLANS[key] = plan
    check(f"{key}: inputs ready ({dataset} test)", bool(plan["ready"]),
          f'{plan["test_samples"]} images, {plan["test_subjects"]} drivers')
    check(f"{key}: expected test size {expected_n}", plan["test_samples"] == expected_n)
    check(f"{key}: no training recorded in the plan", plan["training_performed"] is False)

# Pipeline wiring: the demo/pipeline must load the same eye and yawn checkpoints, and report
# which distraction model it ships.
cfg = json.loads((REPO / "configs/final_pipeline.json").read_text())
dist_default = REPO / cfg.get("distraction_model_dir", "")
dist_selected = within(REPO, read_json(REPO / TASKS["distraction"][0])["model_dir"])
print()
print("Pipeline distraction model (default, fine-tuned for frontal dashcam):", cfg.get("distraction_model_dir"))
check("pipeline distraction model folder exists", (dist_default / "best.pt").is_file())
print("   hash:", sha256(dist_default / "best.pt")[:16], "(not equal to the State Farm model on purpose)")
print("State Farm original model (CLI --distraction-model original):", dist_selected.relative_to(REPO))

face_ok = sha256(REPO / "data/models/face_landmarker.task") == read_json(REPO / "configs/video_demo.json")["face_model_sha256"]
check("MediaPipe face model hash matches", face_ok)
det = read_json(REPO / "configs/object_detection.json")
check("YOLO weights hash matches", sha256(REPO / det["weights"]) == det["weights_sha256"])

print()
print("T0 RESULT:", "ALL PASS" if all(results_t0) else "SOMETHING FAILED, do not run T1 until fixed")
"""),
    cell("markdown", """
## T1. Re-run the three component tests (only when T0 is all PASS)

Each test calls the same frozen evaluator Codex used, into a **new** folder, then compares with the
original saved result: documented accuracy/macro-F1 within 0.5 percentage points, and the number of
test images whose predicted label differs from the original run (expect 0 or a handful from floating
point ties).
"""),
    cell("code", """
from src.eval.frozen_distraction import evaluate

ORIGINAL = {
    "distraction": REPO / "results/testing/state_farm_resnet18_frozen",
    "eye": REPO / "results/testing/rt_bene_efficientnet_b0_threshold_frozen",
    "yawn": REPO / "results/testing/yawdd_efficientnet_b0_frozen",
}
FOLDER = {"distraction": "state_farm", "eye": "rt_bene", "yawn": "yawdd"}
BATCH = {"distraction": 32, "eye": 16, "yawn": 16}

def read_predictions(folder):
    with (folder / "test_predictions.csv").open(newline="", encoding="utf-8") as stream:
        return {r["path"]: r["prediction"] for r in csv.DictReader(stream)}

COMPARISON = {}

def run_and_compare(key):
    sel_path = REPO / TASKS[key][0]
    out = OUT / FOLDER[key]
    print(f"--- {key}: running {TASKS[key][1]} test on {DEVICE} ...", flush=True)
    new = evaluate(REPO, out, device=DEVICE, batch_size=BATCH[key], selection_path=sel_path)
    old = json.loads((ORIGINAL[key] / "summary.json").read_text())
    new_pred, old_pred = read_predictions(out), read_predictions(ORIGINAL[key])
    differing = sum(new_pred[p] != old_pred[p] for p in old_pred) if set(new_pred) == set(old_pred) else -1
    row = {
        "images": new["test_samples"],
        "accuracy_old": old["accuracy"], "accuracy_new": new["accuracy"],
        "macro_f1_old": old["macro_f1"], "macro_f1_new": new["macro_f1"],
        "predictions_differing": differing,
        "seconds": new["inference_seconds"],
    }
    row["pass"] = (abs(row["macro_f1_new"] - row["macro_f1_old"]) <= 0.005
                   and abs(row["accuracy_new"] - row["accuracy_old"]) <= 0.005
                   and 0 <= differing <= max(5, int(0.001 * row["images"])))
    COMPARISON[key] = row
    return row

if RUN_T1:
    run_and_compare("distraction")
else:
    print("T1 disabled. Set RUN_T1 = True in the second cell and Run All.")
"""),
    cell("code", """
if RUN_T1:
    run_and_compare("eye")
"""),
    cell("code", """
if RUN_T1:
    run_and_compare("yawn")
"""),
    cell("markdown", """
## Summary
"""),
    cell("code", """
if RUN_T1 and COMPARISON:
    print(f'{"test":<13}{"images":>8}{"macro-F1 old":>14}{"macro-F1 new":>14}{"acc old":>10}{"acc new":>10}{"pred diffs":>12}{"sec":>7}  result')
    for key, r in COMPARISON.items():
        print(f'{key:<13}{r["images"]:>8}{100*r["macro_f1_old"]:>13.2f}%{100*r["macro_f1_new"]:>13.2f}%'
              f'{100*r["accuracy_old"]:>9.2f}%{100*r["accuracy_new"]:>9.2f}%{r["predictions_differing"]:>12}{r["seconds"]:>7.0f}  '
              + ("PASS" if r["pass"] else "FAIL"))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "T0_T1_summary.json").write_text(json.dumps({"T0_all_pass": all(results_t0), "T1": COMPARISON}, indent=2))
    print()
    print("T1 RESULT:", "ALL PASS" if all(r["pass"] for r in COMPARISON.values()) else "A TEST DISAGREES WITH ITS ORIGINAL RESULT")
    print("Saved:", OUT / "T0_T1_summary.json")
else:
    print("Nothing to summarize yet.")
"""),
]


def main():
    notebook = {
        "cells": CELLS,
        "metadata": {"kernelspec": {"display_name": "Python 3 (ipykernel)", "language": "python", "name": "python3"}},
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    target = ROOT / "notebooks/final_component_tests.ipynb"
    target.write_text(json.dumps(notebook, indent=1), encoding="utf-8")
    print("wrote", target)


if __name__ == "__main__":
    main()
