"""Joint supervised prototype. Never infers missing targets or scores test images."""

import argparse
import csv
import hashlib
import json
import platform
import time
from pathlib import Path, PurePosixPath

import torch
import yaml
from torch.utils.data import DataLoader, WeightedRandomSampler

from src.data.manifest import load_manifest
from src.data.mrl import ImageDataset
from src.data.schema import DISTRACTION, EYE_STATE, YAWNING
from src.data.splits import assert_no_leakage, saved_splits
from src.eval.metrics import classification_metrics, save_metrics
from src.models.shared_driver import HEAD_SIZES, SharedDriverCNN
from src.train.hard_negatives import sha256
from src.train.losses import masked_cross_entropy
from src.train.phase1 import (
    image_transform,
    restore_rng,
    rng_snapshot,
    seed_everything,
    training_class_weights,
)

TASKS = tuple(HEAD_SIZES)
LABEL_KEYS = dict(zip(TASKS, ("label_distraction", "label_drowsiness", "label_yawning")))
CLASS_IDS = {"distraction": [0, 1, 2, 3, 5], "eye_state": [0, 1], "yawning": [0, 1]}
NAMES = {
    "distraction": [DISTRACTION[i] for i in CLASS_IDS["distraction"]],
    "eye_state": list(EYE_STATE),
    "yawning": list(YAWNING),
}
LIMITS = [
    "No gaze-off-road, head-nod or verified overall Alert supervision.",
    "Eye crops and face crops are distinct views, not full-frame eye/yawn supervision.",
    "Independent datasets do not establish simultaneous cue accuracy "
    "or cross-source identity independence.",
    "Frame validation is not event/temporal or truck-cab validation; DMD remains untouched.",
    "Validation drivers have been reused for development; scores are not fresh test evidence.",
]


def load_sources(config, locations):
    if config.get("evaluate_test") is not False or set(locations) != set(TASKS):
        raise ValueError("All three known sources and no test evaluation are required")
    sources = {}
    merged = {split: [] for split in ("train", "val", "test")}
    for task in TASKS:
        spec, loc = config["sources"][task], locations[task]
        root, split = Path(loc["root"]), Path(loc["splits"])
        if sha256(root / "manifest.csv") != spec["manifest_sha256"]:
            raise ValueError(f"{task}: wrong manifest; preserve original data")
        if sha256(split) != spec["splits_sha256"]:
            raise ValueError(f"{task}: wrong saved split; do not resplit")
        rows = load_manifest(root / "manifest.csv")
        if {row["dataset"] for row in rows} != {spec["dataset"]}:
            raise ValueError(f"{task}: unexpected dataset (DMD is never allowed)")
        # Files must exist already: saved_splits must never create a new partition here.
        parts = saved_splits(rows, split)
        for name, group in parts.items():
            if {r[LABEL_KEYS[task]] for r in group} != set(CLASS_IDS[task]):
                raise ValueError(f"{task}/{name}: missing or unsupported labels")
            for row in group:
                if any(row.get(key, -1) != -1 for t, key in LABEL_KEYS.items() if t != task):
                    raise ValueError("Unreviewed simultaneous labels; do not invent cue targets")
                path = PurePosixPath(row["path"])
                if path.is_absolute() or ".." in path.parts or ":" in str(path):
                    raise ValueError("Sample escapes prepared root")
            if name != "test" and any(not (root / r["path"]).is_file() for r in group[:3]):
                raise FileNotFoundError(f"{task}/{name}: prepared sample missing")
            merged[name].extend(group)
        sources[task] = {"root": root, "parts": parts}
    assert_no_leakage(merged)
    return sources


def readiness(sources):
    return {
        "supported_prototype_ready": True,
        "full_proposal_ready": False,
        "test_images_scored": False,
        "limits": LIMITS,
        "sources": {
            task: {
                name: {
                    "images": len(rows),
                    "driver_groups": len({r["subject_id"] for r in rows}),
                    "labels": {
                        NAMES[task][i]: sum(r[LABEL_KEYS[task]] == c for r in rows)
                        for i, c in enumerate(CLASS_IDS[task])
                    },
                }
                for name, rows in source["parts"].items()
            }
            for task, source in sources.items()
        },
    }


class SharedSamples:
    def __init__(self, sources, split, size, train=False, augmentation="driver"):
        self.datasets = {}
        self.entries = []
        self.weights = []
        for task, source in sources.items():
            rows = source["parts"][split]
            self.datasets[task] = ImageDataset(
                source["root"], rows, image_transform(size, train, augmentation)
            )
            self.entries.extend((task, i) for i in range(len(rows)))
            self.weights.extend([1.0 / len(rows)] * len(rows))

    def __len__(self):
        return len(self.entries)

    def __getitem__(self, index):
        task, local_index = self.entries[index]
        sample = self.datasets[task][local_index]
        targets = torch.full((len(TASKS),), -1, dtype=torch.long)
        targets[TASKS.index(task)] = CLASS_IDS[task].index(sample[LABEL_KEYS[task]])
        return {
            "image": sample["image"],
            "targets": targets,
            "task": task,
            "path": self.datasets[task].rows[local_index]["path"],
            "subject_id": sample["subject_id"],
        }


def joint_loss(outputs, targets, weights):
    active = [t for i, t in enumerate(TASKS) if (targets[:, i] != -1).any()]
    if not active:
        raise ValueError("Batch contains no supervision")
    return sum(
        masked_cross_entropy(outputs[t], targets[:, TASKS.index(t)], weights[t]) for t in active
    ) / len(active)


def validation(model, loader, device):
    truth, predicted, records = ({t: [] for t in TASKS} for _ in range(3))
    model.eval()
    with torch.inference_mode():
        for batch in loader:
            outputs = model(batch["image"].to(device))
            for i, task in enumerate(TASKS):
                probs = outputs[task].softmax(1).cpu()
                for n in (batch["targets"][:, i] != -1).nonzero().flatten().tolist():
                    label, prediction = int(batch["targets"][n, i]), int(probs[n].argmax())
                    truth[task].append(label)
                    predicted[task].append(prediction)
                    records[task].append(
                        {
                            "path": batch["path"][n],
                            "subject_id": batch["subject_id"][n],
                            "truth": label,
                            "prediction": prediction,
                            **{f"p{j}": float(p) for j, p in enumerate(probs[n])},
                        }
                    )
    reports = {t: classification_metrics(truth[t], predicted[t], NAMES[t]) for t in TASKS}
    return reports, records


def save_validation(output, reports, records):
    for task in TASKS:
        save_metrics(reports[task], output, "val_" + task)
        with (output / f"val_{task}_predictions.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(records[task][0]))
            writer.writeheader()
            writer.writerows(records[task])


def atomic_save(value, path):
    temporary = path.with_suffix(".tmp")
    torch.save(value, temporary)
    temporary.replace(path)


def train(config, locations, output, source_identity, device="cuda", resume=None):
    if config["model"] != "efficientnet_b0" or config["warmup_epochs"] != 1:
        raise ValueError("Only the reviewed EfficientNet recipe is supported")
    sources = load_sources(config, locations)
    identity = {"config": config, "source_identity": source_identity}
    signature = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise ValueError("Use a new output folder; preserve earlier results")
    state = torch.load(resume, map_location="cpu", weights_only=True) if resume else None
    if state and state["signature"] != signature:
        raise ValueError("Resume source/config/data differ")
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Select a Kaggle GPU")
    seed_everything(config["seed"])
    dataset = SharedSamples(sources, "train", config["image_size"], True, config["augmentation"])
    val_data = SharedSamples(sources, "val", config["image_size"])
    generator = torch.Generator().manual_seed(config["seed"])
    sampler = WeightedRandomSampler(dataset.weights, len(dataset), generator=generator)
    loaders = {
        "train": DataLoader(
            dataset,
            sampler=sampler,
            generator=generator,
            batch_size=config["batch_size"],
            num_workers=config["num_workers"],
        ),
        "val": DataLoader(
            val_data,
            batch_size=config["batch_size"],
            num_workers=config["num_workers"],
            generator=torch.Generator().manual_seed(config["seed"] + 1),
        ),
    }
    model = SharedDriverCNN(pretrained=config["pretrained"] and state is None).to(device)
    encoder_ids = {id(p) for p in model.encoder.parameters()}
    optimizer = torch.optim.AdamW(
        [
            {"params": model.encoder.parameters(), "lr": config["encoder_learning_rate"]},
            {
                "params": [p for p in model.parameters() if id(p) not in encoder_ids],
                "lr": config["head_learning_rate"],
            },
        ],
        weight_decay=config["weight_decay"],
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config["epochs"])
    weights, counts = {}, {}
    for task in TASKS:
        count, _, weight = training_class_weights(
            sources[task]["parts"]["train"], CLASS_IDS[task], device, LABEL_KEYS[task]
        )
        counts[task], weights[task] = count, weight
    start, best, best_epoch, stale, history = 1, -1.0, 0, 0, []
    if state:
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        start, best, best_epoch, stale, history = (
            state["epoch"] + 1,
            state["best_score"],
            state["best_epoch"],
            state["stale"],
            state["history"],
        )
        restore_rng(state["rng"], loaders)
    output.mkdir(parents=True)
    (output / "run_identity.json").write_text(json.dumps(identity, indent=2))
    (output / "environment.json").write_text(
        json.dumps(
            {
                "python": platform.python_version(),
                "torch": str(torch.__version__),
                "device": device,
                "gpu": torch.cuda.get_device_name(0) if device == "cuda" else None,
                "torch_cuda": torch.version.cuda,
            },
            indent=2,
        )
    )
    (output / "readiness.json").write_text(json.dumps(readiness(sources), indent=2))
    (output / "used_splits.json").write_text(
        json.dumps({t: s["parts"] for t, s in sources.items()}, indent=2)
    )
    (output / "class_counts.json").write_text(json.dumps(counts, indent=2))
    if state:
        atomic_save(state["best_model"], output / "best.pt")
        atomic_save(state, output / "last.pt")
        save_validation(output, state["best_reports"], state["best_records"])
    print(
        "Task-balanced sampling: one third per source in expectation, with replacement.", flush=True
    )
    print("Training draws per epoch:", len(dataset), "| Test scoring: False", flush=True)
    for epoch in range(start, config["epochs"] + 1):
        if stale >= config["early_stopping_patience"]:
            break
        began = time.monotonic()
        for p in model.encoder.parameters():
            p.requires_grad_(epoch > config["warmup_epochs"])
        model.train()
        if epoch <= config["warmup_epochs"]:
            model.encoder.eval()
        total = 0.0
        for batch_no, batch in enumerate(loaders["train"], 1):
            optimizer.zero_grad(set_to_none=True)
            outputs = model(batch["image"].to(device))
            loss = joint_loss(outputs, batch["targets"].to(device), weights)
            loss.backward()
            optimizer.step()
            total += float(loss.detach())
            if batch_no == 1 or batch_no % 100 == 0:
                print(
                    f"Epoch {epoch}/{config['epochs']} batch {batch_no}/{len(loaders['train'])}"
                    f" loss {total / batch_no:.4f}",
                    flush=True,
                )
        print(f"Epoch {epoch}: validating all three original validation cohorts", flush=True)
        reports, records = validation(model, loaders["val"], device)
        score = sum(r["macro_f1"] for r in reports.values()) / len(TASKS)
        improved = score > best + 1e-12
        if improved:
            best, best_epoch, stale = score, epoch, 0
            atomic_save(model.state_dict(), output / "best.pt")
            save_validation(output, reports, records)
        else:
            stale += 1
        scheduler.step()
        row = {
            "epoch": epoch,
            "loss": total / len(loaders["train"]),
            "mean_macro_f1": score,
            "seconds": time.monotonic() - began,
            "tasks": {
                t: {"macro_f1": r["macro_f1"], "accuracy": r["per_class"]["accuracy"]}
                for t, r in reports.items()
            },
        }
        history.append(row)
        best_reports = {t: json.loads((output / f"val_{t}.json").read_text()) for t in TASKS}
        best_records = {}
        for task in TASKS:
            with (output / f"val_{task}_predictions.csv").open() as stream:
                best_records[task] = list(csv.DictReader(stream))
        atomic_save(
            {
                "signature": signature,
                "epoch": epoch,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "best_score": best,
                "best_epoch": best_epoch,
                "stale": stale,
                "history": history,
                "rng": rng_snapshot(loaders),
                "best_model": torch.load(output / "best.pt", map_location="cpu", weights_only=True),
                "best_reports": best_reports,
                "best_records": best_records,
            },
            output / "last.pt",
        )
        (output / "history.json").write_text(json.dumps(history, indent=2))
        print(json.dumps(row), flush=True)
        print("Saved completed-epoch resume checkpoint:", output / "last.pt", flush=True)
    summary = {
        "complete": True,
        "epochs_completed": len(history),
        "best_epoch": best_epoch,
        "mean_validation_macro_f1": best,
        "selection": "equal mean of three raw validation macro-F1 scores; one checkpoint",
        "class_ids": CLASS_IDS,
        "class_names": NAMES,
        "image_size": config["image_size"],
        "test_images_scored": False,
        "full_proposal_ready": False,
        "active_specialists_changed": False,
        "limits": LIMITS,
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--locations", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--source-identity", required=True)
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    train(
        yaml.safe_load(args.config.read_text()),
        json.loads(args.locations.read_text()),
        args.output,
        args.source_identity,
        resume=args.resume,
    )
