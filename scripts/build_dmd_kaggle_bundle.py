"""Build the self-contained Kaggle input folder and notebook for DMD fine-tuning.

python scripts/build_dmd_kaggle_bundle.py
Creates kaggle/dmd_finetune_bundle/ (upload this folder as ONE private Kaggle dataset)
and notebooks/train_distraction_dmd.ipynb. Only dev-safe material is included: DMD
frames already extracted from the three drivers, the selected State Farm checkpoint and
a small State Farm train/validation replay sample. No test images of State Farm.
"""

import json
import shutil
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "kaggle/dmd_finetune_bundle"
CLASS_IDS = [0, 1, 2, 3, 5]


def copy_code():
    for rel in (
        "src/__init__.py",
        "src/models/__init__.py",
        "src/models/baseline.py",
        "src/train/__init__.py",
        "src/train/dmd_finetune.py",
    ):
        target = OUT / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(ROOT / rel, target)


def copy_state_farm(per_class_train=400, per_class_val=120, seed=42):
    splits = json.loads((ROOT / "data/splits/state_farm_splits.json").read_text())["splits"]
    rng = np.random.default_rng(seed)
    subset = {"splits": {}}
    for split, per in (("train", per_class_train), ("val", per_class_val)):
        rows = []
        for cid in CLASS_IDS:
            pool = [r for r in splits[split] if r["label_distraction"] == cid]
            for i in rng.choice(len(pool), min(per, len(pool)), replace=False):
                rows.append(pool[i])
        for row in rows:
            target = OUT / "state_farm" / row["path"]
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(ROOT / "data/state_farm/prepared" / row["path"], target)
        subset["splits"][split] = rows
    (OUT / "state_farm_subset.json").write_text(json.dumps(subset))


def main():
    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True)
    copy_code()
    shutil.copytree(ROOT / "data/dmd_frames/face", OUT / "data/dmd_frames/face")
    selected = json.loads((ROOT / "configs/selected_distraction_checkpoint.json").read_text())
    model_dir = ROOT / selected["model_dir"]
    (OUT / "checkpoint").mkdir()
    shutil.copy(model_dir / "best.pt", OUT / "checkpoint/best.pt")
    shutil.copy(model_dir / "config.yaml", OUT / "checkpoint/config.yaml")
    copy_state_farm()
    (OUT / "BUNDLE_OK.json").write_text(
        json.dumps({"purpose": "DMD frontal distraction fine-tuning", "checkpoint_sha256": selected["checkpoint_sha256"]})
    )
    total = sum(f.stat().st_size for f in OUT.rglob("*") if f.is_file())
    print(f"bundle {OUT} {total / 1e6:.0f} MB, files {sum(1 for f in OUT.rglob('*') if f.is_file())}")
    write_notebook()


def cell(kind, text):
    base = {"cell_type": kind, "metadata": {}, "source": text.strip("\n").splitlines(True)}
    if kind == "code":
        base.update(execution_count=None, outputs=[])
    return base


def write_notebook():
    cells = [
        cell("markdown", """
# Distraction on the frontal dashcam: leave-one-driver-out fine-tuning

Fine-tunes the selected State Farm ResNet18 on DMD frontal-camera frames, with a small
State Farm replay so the old camera is not forgotten. For each of the three DMD drivers
(gA/1, gA/5, gB/6) it trains on the other two and reports on the held-out driver, then
trains one final model on all three. The held-out driver never selects a checkpoint:
the last epoch is always saved.

**Steps:** attach the private dataset `dlcv-dmd-finetune-bundle`, pick a Kaggle GPU kernel,
Run All with `RUN_TRAINING = False` (preflight only), then set it to `True` and Run All.
Download `dmd_finetune_results.zip` from the Output panel into `results/incoming/`.
"""),
        cell("code", """
import json, subprocess, sys, zipfile
from pathlib import Path

RUN_TRAINING = False
EPOCHS = 5
SF_MASSES = [0.3, 0.5]   # share of each batch drawn from State Farm replay
DRIVERS = ['gA/1', 'gA/5', 'gB/6', None]   # None = final model on all drivers

import torch
print('GPU available:', torch.cuda.is_available(), '| training enabled:', RUN_TRAINING)
roots = [p.parent for p in Path('/kaggle/input').rglob('BUNDLE_OK.json')]
assert roots, 'Attach the dlcv-dmd-finetune-bundle dataset'
BUNDLE = roots[0]
print('Bundle:', BUNDLE)
"""),
        cell("code", """
# Preflight: counts and a real checkpoint load. No training.
import csv, collections
rows = list(csv.DictReader(open(BUNDLE / 'data/dmd_frames/face/manifest.csv')))
print('DMD frames:', len(rows))
print(collections.Counter((r['driver'], r['label']) for r in rows))
subset = json.loads((BUNDLE / 'state_farm_subset.json').read_text())['splits']
print({k: len(v) for k, v in subset.items()})
missing = [r['path'] for r in rows if not (BUNDLE / 'data/dmd_frames/face' / r['path']).is_file()]
missing += [r['path'] for v in subset.values() for r in v if not (BUNDLE / 'state_farm' / r['path']).is_file()]
assert not missing, missing[:3]
sys.path.insert(0, str(BUNDLE))
from src.models.baseline import build_baseline
m = build_baseline(5, pretrained=False, model_name='resnet18')
m.load_state_dict(torch.load(BUNDLE / 'checkpoint/best.pt', map_location='cpu', weights_only=True))
print('Preflight OK')
"""),
        cell("code", """
OUT = Path('/kaggle/working/dmd_finetune')
if RUN_TRAINING:
    for mass in SF_MASSES:
        for driver in DRIVERS:
            tag = f"sf{int(mass * 100)}_{driver.replace('/', '-') if driver else 'all'}"
            cmd = [sys.executable, '-m', 'src.train.dmd_finetune',
                   '--frames', str(BUNDLE / 'data/dmd_frames/face'),
                   '--init', str(BUNDLE / 'checkpoint'),
                   '--sf-root', str(BUNDLE / 'state_farm'),
                   '--sf-splits', str(BUNDLE / 'state_farm_subset.json'),
                   '--sf-mass', str(mass), '--epochs', str(EPOCHS),
                   '--out', str(OUT / tag)]
            if driver:
                cmd += ['--holdout', driver]
            print('>>', tag, flush=True)
            subprocess.run(cmd, cwd=BUNDLE, check=True)
else:
    print('Training disabled: set RUN_TRAINING = True and Run All.')
"""),
        cell("code", """
# Summary of held-out macro-F1 per epoch (reporting only; last epoch is the saved model).
if RUN_TRAINING:
    for report in sorted(OUT.glob('*/report.json')):
        r = json.loads(report.read_text())
        line = [f"e{h['epoch']}: held={h['holdout']['macro_f1']:.3f} sf={h['sf_val']['macro_f1']:.3f}"
                for h in r['history'] if 'holdout' in h]
        print(report.parent.name, '|', ' | '.join(line) if line else 'final model (no holdout)')
    archive = Path('/kaggle/working/dmd_finetune_results.zip')
    with zipfile.ZipFile(archive, 'w', zipfile.ZIP_DEFLATED) as z:
        for f in OUT.rglob('*'):
            if f.is_file():
                z.write(f, f.relative_to(OUT.parent))
    print('Wrote', archive, archive.stat().st_size // 1_000_000, 'MB')
"""),
    ]
    notebook = {
        "cells": cells,
        "metadata": {"kernelspec": {"display_name": "Python 3 (ipykernel)", "language": "python", "name": "python3"}},
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    (ROOT / "notebooks/train_distraction_dmd.ipynb").write_text(json.dumps(notebook, indent=1))
    print("notebook written")


if __name__ == "__main__":
    main()
