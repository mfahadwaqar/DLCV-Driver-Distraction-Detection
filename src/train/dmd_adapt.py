"""Adapt the distraction head to the DMD camera with a frozen State Farm backbone.

Features come from the selected State Farm ResNet18 (fc removed). A new linear head
is trained on DMD frames from the dev driver (gA/1) plus a State Farm replay sample so
the old camera is not forgotten. Test drivers (gA/5, gB/6) are never read here.

python -m src.train.dmd_adapt --view face --train-sessions s1 s2 --val-sessions s3
"""

import argparse
import json
import shutil
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

from src.demo.run import Classifier
from src.eval.dmd_events import DMD_FPS, frame_labels, load_intervals
from src.eval.dmd_run import discover

ROOT = Path(__file__).resolve().parents[2]
CLASS_IDS = [0, 1, 2, 3, 5]
NAME_TO_ID = {
    "Safe driving": 0,
    "Cell Phone Usage": 1,
    "Eating or drinking": 2,
    "Other object": 3,
    "Talking to passenger": 5,
}


def features(classifier, images, batch=64):
    model = classifier.model
    fc, model.fc = model.fc, torch.nn.Identity()
    out = []
    try:
        for i in range(0, len(images), batch):
            tensors = [classifier.transform(Image.fromarray(img)) for img in images[i : i + batch]]
            with torch.inference_mode():
                out.append(model(torch.stack(tensors)).numpy())
    finally:
        model.fc = fc
    return np.concatenate(out) if out else np.zeros((0, fc.in_features))


def dmd_frames(rec, sample_fps):
    """RGB frames and class ids for labelled action frames of one recording."""
    intervals = load_intervals(rec.annotation)
    cap = cv2.VideoCapture(str(rec.video))
    fps = cap.get(cv2.CAP_PROP_FPS) or DMD_FPS
    stride = max(1, round(fps / sample_fps))
    images, labels, index = [], [], 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if index % stride == 0:
            name = frame_labels(intervals, [index / fps], "action")[0]
            if name in NAME_TO_ID:
                images.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                labels.append(NAME_TO_ID[name])
        index += 1
    cap.release()
    return images, np.array(labels)


def state_farm_sample(split, per_class, seed):
    rows = json.loads((ROOT / "data/splits/state_farm_splits.json").read_text())["splits"][split]
    rng = np.random.default_rng(seed)
    picked = []
    for cid in CLASS_IDS:
        pool = [r for r in rows if r["label_distraction"] == cid]
        idx = rng.choice(len(pool), min(per_class, len(pool)), replace=False)
        picked += [pool[i] for i in idx]
    base = ROOT / "data/state_farm/prepared"
    images = [np.array(Image.open(base / r["path"]).convert("RGB")) for r in picked]
    return images, np.array([r["label_distraction"] for r in picked])


def macro_f1(y, pred):
    return float(f1_score(y, pred, labels=sorted(set(y)), average="macro", zero_division=0))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--view", choices=["face", "body"], default="face")
    parser.add_argument("--driver", default="gA/1")
    parser.add_argument("--train-sessions", nargs="+", default=["s1", "s2"])
    parser.add_argument("--val-sessions", nargs="+", default=["s3"])
    parser.add_argument("--sample-fps", type=float, default=3.0)
    parser.add_argument("--sf-per-class", type=int, default=300)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    selected = json.loads((ROOT / "configs/selected_distraction_checkpoint.json").read_text())
    folder = ROOT / selected["model_dir"]
    classifier = Classifier(folder, "label_distraction", "cpu")
    recs = {
        r.session: r
        for r in discover("dev", distraction_view=args.view)
        if r.kind == "distraction" and r.driver == args.driver
    }
    data = {}
    for part, sessions in (("train", args.train_sessions), ("val", args.val_sessions)):
        xs, ys = [], []
        for session in sessions:
            images, labels = dmd_frames(recs[session], args.sample_fps)
            print(part, session, len(images), np.bincount(labels, minlength=6)[CLASS_IDS], flush=True)
            xs.append(features(classifier, images))
            ys.append(labels)
        data[part] = (np.concatenate(xs), np.concatenate(ys))
    sf = {}
    for part, split, per in (("train", "train", args.sf_per_class), ("val", "val", 150)):
        images, labels = state_farm_sample(split, per, args.seed)
        sf[part] = (features(classifier, images), labels)
    x_dmd, y_dmd = data["train"]
    x_sf, y_sf = sf["train"]
    # Balance the two cameras and the classes inside each camera.
    def weights(y, total):
        counts = np.bincount(y, minlength=6)
        return total / (len(set(y)) * counts[y])

    w = np.concatenate([weights(y_dmd, 1.0) / len(y_dmd) * len(y_dmd), weights(y_sf, 1.0)])
    w = w / w.mean()
    x_all = np.concatenate([x_dmd, x_sf])
    y_all = np.concatenate([y_dmd, y_sf])

    fc = classifier.model.fc
    original = {
        "dmd_val": macro_f1(
            data["val"][1],
            np.array(CLASS_IDS)[(data["val"][0] @ fc.weight.detach().numpy().T + fc.bias.detach().numpy()).argmax(1)],
        ),
        "sf_val": macro_f1(
            sf["val"][1],
            np.array(CLASS_IDS)[(sf["val"][0] @ fc.weight.detach().numpy().T + fc.bias.detach().numpy()).argmax(1)],
        ),
    }
    print("original", original, flush=True)
    results = []
    for c in (0.01, 0.1, 1.0, 10.0):
        clf = LogisticRegression(C=c, max_iter=3000)
        clf.fit(x_all, y_all, sample_weight=w)
        scores = {
            "C": c,
            "dmd_val": macro_f1(data["val"][1], clf.predict(data["val"][0])),
            "sf_val": macro_f1(sf["val"][1], clf.predict(sf["val"][0])),
        }
        results.append((scores, clf))
        print(scores, flush=True)
    # Prefer the best DMD validation score whose State Farm score stays within 10 points.
    eligible = [(s, m) for s, m in results if s["sf_val"] >= original["sf_val"] - 0.10]
    if not eligible:
        print("No eligible head: State Farm retention failed for every C")
        return
    best_scores, best = max(eligible, key=lambda item: item[0]["dmd_val"])
    order = [list(best.classes_).index(c) for c in CLASS_IDS]
    state = {k: v.clone() for k, v in classifier.model.state_dict().items()}
    state["fc.weight"] = torch.tensor(best.coef_[order], dtype=torch.float32)
    state["fc.bias"] = torch.tensor(best.intercept_[order], dtype=torch.float32)
    tag = f"{args.view}_{args.driver.replace('/', '-')}_{time.strftime('%Y%m%d-%H%M%S')}"
    out = ROOT / "results/dmd_adapt" / tag / "model"
    out.mkdir(parents=True)
    torch.save(state, out / "best.pt")
    shutil.copy(folder / "config.yaml", out / "config.yaml")
    report = {
        "args": vars(args),
        "original": original,
        "chosen": best_scores,
        "all": [s for s, _ in results],
        "model_dir": str(out.relative_to(ROOT)),
        "test_drivers_read": False,
    }
    (out.parent / "report.json").write_text(json.dumps(report, indent=2))
    print("saved", out)
    yaml.safe_load((out / "config.yaml").read_text())


if __name__ == "__main__":
    main()
