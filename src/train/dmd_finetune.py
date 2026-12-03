"""Fine-tune the State Farm ResNet18 on DMD frontal frames with State Farm replay.

Leave-one-driver-out: pass --holdout gA/5 to train on the other drivers and report on
the held-out driver every epoch (reporting only; the last epoch is always saved, so
the held-out driver never selects anything). Without --holdout it trains on all drivers.

python -m src.train.dmd_finetune --frames data/dmd_frames/face --holdout gA/5
Runs on CPU or CUDA (Kaggle). Paths are arguments so the same file works in a notebook.
"""

import argparse
import csv
import json
import shutil
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from PIL import Image
from sklearn.metrics import f1_score
from torch import nn
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import transforms

from src.models.baseline import build_baseline

ROOT = Path(__file__).resolve().parents[2]
CLASS_IDS = [0, 1, 2, 3, 5]
NORM = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])


def train_transform():
    return transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.RandomResizedCrop(224, scale=(0.7, 1.0), ratio=(0.9, 1.1)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(8),
            transforms.ColorJitter(0.3, 0.3, 0.2),
            transforms.ToTensor(),
            NORM,
        ]
    )


def eval_transform():
    return transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(), NORM])


class Frames(Dataset):
    def __init__(self, items, transform):
        self.items, self.transform = items, transform

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        path, label = self.items[i]
        return self.transform(Image.open(path).convert("RGB")), CLASS_IDS.index(label)


def read_manifest(frames_dir):
    with (Path(frames_dir) / "manifest.csv").open(newline="") as stream:
        return [
            {**row, "label": int(row["label"]), "full": str(Path(frames_dir) / row["path"])}
            for row in csv.DictReader(stream)
        ]


def state_farm_items(sf_root, splits_path, split, per_class, seed):
    rows = json.loads(Path(splits_path).read_text())["splits"][split]
    rng = np.random.default_rng(seed)
    items = []
    for cid in CLASS_IDS:
        pool = [r for r in rows if r["label_distraction"] == cid]
        for i in rng.choice(len(pool), min(per_class, len(pool)), replace=False):
            items.append((str(Path(sf_root) / pool[i]["path"]), cid))
    return items


def balanced_weights(labels, mass):
    counts = {c: labels.count(c) for c in set(labels)}
    return [mass / (len(counts) * counts[c]) for c in labels]


@torch.inference_mode()
def evaluate(model, items, device):
    model.eval()
    loader = DataLoader(Frames(items, eval_transform()), batch_size=64, num_workers=0)
    truth, pred = [], []
    for x, y in loader:
        pred += model(x.to(device)).argmax(1).cpu().tolist()
        truth += y.tolist()
    labels = sorted(set(truth))
    per_class = f1_score(truth, pred, labels=labels, average=None, zero_division=0)
    return {
        "n": len(truth),
        "macro_f1": float(np.mean(per_class)),
        "per_class_f1": {str(CLASS_IDS[c]): float(v) for c, v in zip(labels, per_class, strict=True)},
        "accuracy": float(np.mean(np.array(truth) == np.array(pred))),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--frames", default=str(ROOT / "data/dmd_frames/face"))
    parser.add_argument("--init", help="folder with best.pt + config.yaml (State Farm ResNet18)")
    parser.add_argument("--sf-root", default=str(ROOT / "data/state_farm/prepared"))
    parser.add_argument("--sf-splits", default=str(ROOT / "data/splits/state_farm_splits.json"))
    parser.add_argument("--sf-per-class", type=int, default=400)
    parser.add_argument("--sf-mass", type=float, default=0.3)
    parser.add_argument("--holdout")
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    init = Path(args.init or ROOT / json.loads(
        (ROOT / "configs/selected_distraction_checkpoint.json").read_text()
    )["model_dir"])
    rows = read_manifest(args.frames)
    train_rows = [r for r in rows if r["driver"] != args.holdout]
    held_rows = [r for r in rows if r["driver"] == args.holdout]
    if args.holdout and not held_rows:
        raise SystemExit(f"--holdout {args.holdout!r} matches no driver in the manifest")
    dmd_train = [(r["full"], r["label"]) for r in train_rows]
    sf_train = state_farm_items(args.sf_root, args.sf_splits, "train", args.sf_per_class, args.seed)
    sf_val = state_farm_items(args.sf_root, args.sf_splits, "val", 120, args.seed)
    items = dmd_train + sf_train
    labels = [y for _, y in items]
    weights = balanced_weights([y for _, y in dmd_train], 1 - args.sf_mass) + balanced_weights(
        [y for _, y in sf_train], args.sf_mass
    )
    sampler = WeightedRandomSampler(weights, num_samples=len(dmd_train), replacement=True)
    loader = DataLoader(
        Frames(items, train_transform()), batch_size=args.batch, sampler=sampler, num_workers=0
    )
    model = build_baseline(len(CLASS_IDS), pretrained=False, model_name="resnet18")
    model.load_state_dict(torch.load(init / "best.pt", map_location="cpu", weights_only=True))
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    loss_fn = nn.CrossEntropyLoss()
    history, began = [], time.time()
    start = {"sf_val": evaluate(model, sf_val, device)}
    if held_rows:
        start["holdout"] = evaluate(model, [(r["full"], r["label"]) for r in held_rows], device)
    print("epoch 0", json.dumps({k: round(v["macro_f1"], 3) for k, v in start.items()}), flush=True)
    history.append({"epoch": 0, **start})
    for epoch in range(1, args.epochs + 1):
        model.train()
        total = 0.0
        for x, y in loader:
            optimizer.zero_grad()
            loss = loss_fn(model(x.to(device)), y.to(device))
            loss.backward()
            optimizer.step()
            total += loss.item() * len(y)
        entry = {"epoch": epoch, "train_loss": total / len(dmd_train),
                 "sf_val": evaluate(model, sf_val, device)}
        if held_rows:
            entry["holdout"] = evaluate(model, [(r["full"], r["label"]) for r in held_rows], device)
        history.append(entry)
        print(f"epoch {epoch} loss {entry['train_loss']:.3f}",
              {k: round(v["macro_f1"], 3) for k, v in entry.items() if isinstance(v, dict)},
              f"{time.time() - began:.0f}s", flush=True)
    out = Path(args.out) / "model"
    out.mkdir(parents=True, exist_ok=True)
    torch.save({k: v.cpu() for k, v in model.state_dict().items()}, out / "best.pt")
    shutil.copy(init / "config.yaml", out / "config.yaml")
    report = {"args": vars(args), "history": history, "n_dmd_train": len(dmd_train),
              "holdout_driver": args.holdout, "labels_train": sorted(set(labels))}
    (Path(args.out) / "report.json").write_text(json.dumps(report, indent=2))
    yaml.safe_load((out / "config.yaml").read_text())
    print("saved", out)


if __name__ == "__main__":
    main()
