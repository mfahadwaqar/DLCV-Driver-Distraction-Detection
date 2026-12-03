"""Score a distraction checkpoint on a fixed image test split (inference only).

python -m src.eval.image_test --model-dir <folder with best.pt+config.yaml> \
    --splits data/splits/state_farm_splits.json --image-root data/state_farm/prepared --out results/testing/x
Reads only the `test` split. Writes summary.json and predictions.csv. Nothing is tuned or trained.
"""

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from sklearn.metrics import confusion_matrix, f1_score, precision_recall_fscore_support

from src.demo.run import Classifier

ROOT = Path(__file__).resolve().parents[2]
CLASS_IDS = [0, 1, 2, 3, 5]
NAMES = {0: "Safe driving", 1: "Phone", 2: "Eating/drinking", 3: "Other object", 5: "Passenger"}


def score(truth, pred, class_ids=CLASS_IDS):
    """Per-class precision/recall/F1, macro-F1 over the classes present in truth, accuracy."""
    truth, pred = np.asarray(truth), np.asarray(pred)
    present = [c for c in class_ids if (truth == c).any()]
    p, r, f, support = precision_recall_fscore_support(
        truth, pred, labels=present, zero_division=0
    )
    return {
        "n": int(len(truth)),
        "accuracy": float((truth == pred).mean()),
        "macro_f1": float(np.mean(f)),
        "per_class": {
            NAMES[c]: {"precision": float(a), "recall": float(b), "f1": float(d), "support": int(s)}
            for c, a, b, d, s in zip(present, p, r, f, support, strict=True)
        },
        "confusion": confusion_matrix(truth, pred, labels=class_ids).tolist(),
    }


def run(model_dir, splits_path, image_root, out_dir, batch=32):
    rows = json.loads(Path(splits_path).read_text())["splits"]["test"]
    classifier = Classifier(model_dir, "label_distraction", "cpu")
    started = time.perf_counter()
    truth, pred = [], []
    for i in range(0, len(rows), batch):
        chunk = rows[i : i + batch]
        tensors = [
            classifier.transform(Image.open(Path(image_root) / r["path"]).convert("RGB"))
            for r in chunk
        ]
        with torch.inference_mode():
            logits = classifier.model(torch.stack(tensors))
        pred += [CLASS_IDS[j] for j in logits.argmax(1).tolist()]
        truth += [r["label_distraction"] for r in chunk]
        if (i // batch) % 20 == 0:
            print(f"  {i + len(chunk)}/{len(rows)}", flush=True)
    summary = score(truth, pred)
    summary["inference_seconds"] = time.perf_counter() - started
    summary["model_dir"] = str(model_dir)
    summary["splits"] = str(splits_path)
    groups = {}
    for key in ("subject_id", "camera"):
        values = [
            r["subject_id"] if key == "subject_id" else r.get("metadata", {}).get("camera")
            for r in rows
        ]
        if len(set(values)) > 1 and None not in values:
            groups[key] = {
                str(v): score(
                    [t for t, g in zip(truth, values, strict=True) if g == v],
                    [p for p, g in zip(pred, values, strict=True) if g == v],
                )["macro_f1"]
                for v in sorted(set(values))
            }
    summary["macro_f1_by_group"] = groups
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    with (out / "predictions.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["path", "label", "prediction"])
        writer.writerows(
            (r["path"], t, p) for r, t, p in zip(rows, truth, pred, strict=True)
        )
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--splits", required=True)
    parser.add_argument("--image-root", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    summary = run(args.model_dir, args.splits, args.image_root, args.out)
    print(f"macro-F1 {summary['macro_f1']:.4f}  accuracy {summary['accuracy']:.4f}  "
          f"({summary['n']} images, {summary['inference_seconds']:.0f}s)")


if __name__ == "__main__":
    main()
