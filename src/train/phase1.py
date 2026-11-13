"""Train B2 on real, subject-disjoint samples. Run training on Kaggle."""

import argparse
import csv
import importlib.metadata
import json
import math
import os
import platform
import random
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision import transforms

from src.data.manifest import load_manifest
from src.data.mrl import ImageDataset, index_mrl
from src.data.schema import DISTRACTION, DROWSINESS, EYE_STATE, YAWNING
from src.data.splits import assert_no_leakage, fast_subset, fingerprint, saved_splits
from src.eval.metrics import classification_metrics, save_metrics
from src.models.baseline import build_baseline
from src.train.hard_negatives import sampling_weights, sha256
from src.train.losses import masked_cross_entropy


def seed_everything(seed):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.set_num_threads(2)


def image_transform(size, train=False, augmentation="baseline"):
    if augmentation not in {"baseline", "driver"}:
        raise ValueError("Unknown augmentation recipe")
    ops = [transforms.Resize((size, size))]
    if train and augmentation == "driver":
        ops.extend(
            [
                transforms.RandomAffine(degrees=5, translate=(0.04, 0.04), scale=(0.95, 1.05)),
                transforms.ColorJitter(brightness=0.25, contrast=0.2, saturation=0.15),
            ]
        )
    elif train:
        ops.append(transforms.RandomHorizontalFlip())
    ops.extend(
        [transforms.ToTensor(), transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])]
    )
    return transforms.Compose(ops)


def collate_samples(batch):
    result = {
        "image": torch.stack([s["image"] for s in batch]),
        "label_drowsiness": torch.tensor([s["label_drowsiness"] for s in batch]),
        "label_distraction": torch.tensor([s["label_distraction"] for s in batch]),
    }
    if any("label_yawning" in sample for sample in batch):
        result["label_yawning"] = torch.tensor([s.get("label_yawning", -1) for s in batch])
    return result


def predict(
    model, loader, device, class_ids, label_key="label_drowsiness", decision_threshold=None
):
    truth, predictions, probabilities = [], [], []
    model.eval()
    with torch.inference_mode():
        for batch in loader:
            probs = model(batch["image"].to(device)).softmax(1).cpu()
            labels = encode_labels(batch[label_key], class_ids)
            valid = labels != -1
            truth.extend(labels[valid].tolist())
            if decision_threshold is None:
                predictions.extend(probs[valid].argmax(1).tolist())
            else:
                if class_ids != [0, 1] or not 0 < decision_threshold < 1:
                    raise ValueError("A fixed score threshold requires binary [0,1] classes")
                predictions.extend((probs[valid, 1].double() > decision_threshold).long().tolist())
            probabilities.extend(probs[valid].tolist())
    return truth, predictions, probabilities


def encode_labels(labels, class_ids):
    """Map supported project states to the single-task classifier's indices."""
    encoded = torch.full_like(labels, -1)
    for index, state in enumerate(class_ids):
        encoded[labels == state] = index
    if ((labels != -1) & (encoded == -1)).any():
        raise ValueError("Sample has a label outside configured class_ids")
    return encoded


def training_class_weights(rows, class_ids, device, label_key="label_drowsiness"):
    """Balance supervised classes using training subjects only."""
    counts = [sum(r[label_key] == state for r in rows) for state in class_ids]
    if any(count == 0 for count in counts):
        raise ValueError("Each configured class needs training samples")
    inverse_roots = [1 / math.sqrt(count) for count in counts]
    scale = len(counts) / sum(inverse_roots)
    weights = [value * scale for value in inverse_roots]
    return counts, weights, torch.tensor(weights, dtype=torch.float32, device=device)


def rng_snapshot(loaders):
    numpy = np.random.get_state()
    return {
        "python": random.getstate(),
        "torch": torch.get_rng_state(),
        "numpy": [numpy[0], numpy[1].tolist(), int(numpy[2]), int(numpy[3]), float(numpy[4])],
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
        "loaders": {name: loader.generator.get_state() for name, loader in loaders.items()},
    }


def restore_rng(state, loaders):
    random.setstate(state["python"])
    torch.set_rng_state(state["torch"])
    numpy = state["numpy"]
    np.random.set_state((numpy[0], np.asarray(numpy[1], dtype=np.uint32), *numpy[2:]))
    if state["cuda"] and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])
    for name, value in state["loaders"].items():
        loaders[name].generator.set_state(value)


def checkpoint_eligible(report, config):
    for key, metric in (("min_closed_precision", "precision"), ("min_closed_recall", "recall")):
        if key in config and report["per_class"][EYE_STATE[1]][metric] + 1e-12 < config[key]:
            return False
    return True


def train(
    config,
    root,
    output,
    split_path,
    manifest=None,
    fast=False,
    device="cpu",
    resume=None,
    init_checkpoint=None,
    hard_negatives=None,
):
    if output.exists() and any(output.iterdir()):
        raise ValueError("Use an empty output directory to preserve previous experiment results")
    label_key = config.get("label_key", "label_drowsiness")
    taxonomies = {
        "label_distraction": DISTRACTION,
        "label_drowsiness": DROWSINESS,
        "label_yawning": YAWNING,
    }
    if label_key not in taxonomies:
        raise ValueError("Unknown classification target")
    taxonomy = taxonomies[label_key]
    rows = load_manifest(manifest) if manifest else index_mrl(root)
    if any(r["dataset"].lower() == "dmd" for r in rows):
        raise ValueError("DMD cannot enter Phase 1 training")
    if config.get("task") == "eye-state":
        if label_key != "label_drowsiness" or {r["dataset"] for r in rows} != {"rt_bene"}:
            raise ValueError("The eye-state recipe requires RT-BENE eye labels")
        taxonomy = EYE_STATE  # Legacy CSV field stores eye labels, not Alert/sleep diagnoses.
    parts = saved_splits(rows, split_path, config["seed"], config["split_fractions"])
    if fast:
        parts = fast_subset(parts, config["fast_samples_per_split"], config["seed"], label_key)
    assert_no_leakage(parts)
    labels = config.get("class_ids", [0, 1])
    if (
        len(labels) < 2
        or len(set(labels)) != len(labels)
        or not set(labels) <= set(range(len(taxonomy)))
    ):
        raise ValueError("Configure at least two distinct project class_ids in taxonomy range")
    if not ({r[label_key] for r in rows} - {-1}) <= set(labels):
        raise ValueError("Dataset labels differ from configured class_ids")
    for split, group in parts.items():
        support = {r[label_key] for r in group} - {-1}
        if not support:
            raise ValueError(f"No supervised samples in {split}")
        if split in ("train", "val") and support != set(labels):
            raise ValueError(
                f"Missing class support in {split}; review subjects without test tuning"
            )
    threshold = config.get("decision_threshold")
    if threshold is not None and (
        config.get("task") != "eye-state"
        or labels != [0, 1]
        or not math.isfinite(threshold)
        or not 0 < threshold < 1
    ):
        raise ValueError("A fixed training decision cutoff requires the binary eye-state task")
    for key in ("min_closed_precision", "min_closed_recall"):
        if key in config and (config.get("task") != "eye-state" or not 0 <= config[key] <= 1):
            raise ValueError("Invalid validation eye-state selection floor")
    initial_sha, sampling, mining_sha = None, None, None
    if init_checkpoint is not None or hard_negatives is not None:
        if (
            init_checkpoint is None
            or hard_negatives is None
            or fast
            or config.get("task") != "eye-state"
            or config["pretrained"] is not False
            or config.get("evaluate_test") is not False
        ):
            raise ValueError(
                "Eye fine-tuning requires initialization, training mining and no fast/test scoring"
            )
        initial_sha = sha256(init_checkpoint)
        if initial_sha != config["initial_checkpoint_sha256"]:
            raise ValueError("Fine-tuning initial checkpoint SHA-256 differs")
        sampling = sampling_weights(
            parts["train"], hard_negatives, initial_sha, config["hard_negative_sampling_weight"]
        )
        mining_sha = sha256(hard_negatives)
    elif config.get("initial_checkpoint_sha256"):
        raise ValueError("This fine-tuning recipe requires --init-checkpoint and --hard-negatives")
    seed_everything(config["seed"])
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable; select a Kaggle GPU")
    output.mkdir(parents=True, exist_ok=True)
    evaluate_test = config.get("evaluate_test", True)
    if not isinstance(evaluate_test, bool):
        raise ValueError("evaluate_test must be boolean")
    loaders = {}
    for name in ("train", "val", "test") if evaluate_test else ("train", "val"):
        group = parts[name]
        dataset = ImageDataset(
            root,
            group,
            image_transform(
                config["image_size"], name == "train", config.get("augmentation", "baseline")
            ),
        )
        generator = torch.Generator().manual_seed(config["seed"])
        sampler = (
            WeightedRandomSampler(sampling, len(group), replacement=True, generator=generator)
            if name == "train" and sampling is not None
            else None
        )
        loaders[name] = DataLoader(
            dataset,
            batch_size=config["batch_size"],
            shuffle=name == "train" and sampler is None,
            sampler=sampler,
            num_workers=config["num_workers"],
            collate_fn=collate_samples,
            generator=generator,
        )
    model = build_baseline(
        len(labels), config["pretrained"], config.get("model", "mobilenet_v3_small")
    ).to(device)
    if init_checkpoint is not None:
        model.load_state_dict(torch.load(init_checkpoint, map_location=device, weights_only=True))
    optimizer_name = config.get("optimizer", "adam")
    if optimizer_name not in {"adam", "adamw"}:
        raise ValueError("Unknown optimizer")
    optimizer_class = torch.optim.AdamW if optimizer_name == "adamw" else torch.optim.Adam
    optimizer = optimizer_class(
        model.parameters(), lr=config["learning_rate"], weight_decay=config.get("weight_decay", 0.0)
    )
    train_counts, weight_values, class_weights = training_class_weights(
        parts["train"], labels, device, label_key
    )
    print(
        json.dumps({"train_class_counts": train_counts, "class_weights": weight_values}), flush=True
    )
    best, history = -1.0, []
    names = [taxonomy[state] for state in labels]
    epochs = config["fast_epochs"] if fast else config["epochs"]
    if epochs < 1:
        raise ValueError("At least one epoch required")
    schedule = config.get("scheduler", "none")
    if schedule not in {"none", "cosine"}:
        raise ValueError("Unknown learning rate schedule")
    scheduler = (
        torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
        if schedule == "cosine"
        else None
    )
    patience = config.get("early_stopping_patience", 0)
    if not isinstance(patience, int) or patience < 0:
        raise ValueError("early_stopping_patience must be a nonnegative integer")
    stale, best_epoch = 0, None
    save_state = config.get("save_training_state", False)
    source = Path(__file__).resolve().parents[2] / "SOURCE_COMMIT"
    signature = {
        "config": config,
        "data_fingerprint": fingerprint(rows),
        "fast": fast,
        "source_identity": source.read_text().strip() if source.exists() else "local-unbundled",
    }
    if initial_sha is not None:
        signature.update(initial_checkpoint_sha256=initial_sha, mining_manifest_sha256=mining_sha)
    start_epoch, best_weights = 0, None
    if resume is not None:
        state = torch.load(resume, map_location="cpu", weights_only=True)
        if state["signature"] != signature:
            raise ValueError("Resume checkpoint config or input fingerprint differs")
        start_epoch = state["next_epoch"]
        if start_epoch >= epochs or (patience and state["stale"] >= patience):
            raise ValueError("Checkpoint already completed its training schedule")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        if scheduler is not None:
            scheduler.load_state_dict(state["scheduler"])
        best, best_epoch, stale = state["best"], state["best_epoch"], state["stale"]
        history, best_weights = state["history"], state["best_model"]
        torch.save(best_weights, output / "best.pt")
        restore_rng(state["rng"], loaders)
    elif init_checkpoint is not None:
        actual, predicted, _ = predict(model, loaders["val"], device, labels, label_key, threshold)
        initial = classification_metrics(actual, predicted, names)
        if not checkpoint_eligible(initial, config):
            raise ValueError("The initial checkpoint does not meet the frozen validation floors")
        best, best_epoch = initial["macro_f1"], 0
        best_weights = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        torch.save(best_weights, output / "best.pt")
        save_metrics(initial, output, "initial_val")
        history.append(
            {
                "epoch": 0,
                "train_loss": None,
                "val_macro_f1": best,
                "checkpoint_eligible": True,
                "stage": "initial weights; no update",
            }
        )
        print(json.dumps(history[-1]), flush=True)
    for epoch in range(start_epoch, epochs):
        model.train()
        loss_sum, count = 0.0, 0
        epoch_started = time.perf_counter()
        for step, batch in enumerate(loaders["train"], 1):
            x = batch["image"].to(device)
            y = encode_labels(batch[label_key], labels).to(device)
            # MobileNet batchnorm needs >1 value per channel at the final feature map.
            if len(x) == 1 and config["image_size"] <= 32:
                raise ValueError("Increase image size or batch size for batch normalization")
            optimizer.zero_grad(set_to_none=True)
            loss = masked_cross_entropy(model(x), y, weight=class_weights)
            loss.backward()
            optimizer.step()
            valid = int((y != -1).sum())
            loss_sum += loss.item() * valid
            count += valid
            every = config.get("log_every_batches", 0)
            if every and (step == 1 or step % every == 0 or step == len(loaders["train"])):
                print(
                    json.dumps(
                        {
                            "epoch": epoch + 1,
                            "batch": step,
                            "batches": len(loaders["train"]),
                            "seconds": round(time.perf_counter() - epoch_started, 1),
                        }
                    ),
                    flush=True,
                )
        actual, predicted, _ = predict(model, loaders["val"], device, labels, label_key, threshold)
        val = classification_metrics(actual, predicted, names)
        eligible = checkpoint_eligible(val, config)
        history.append(
            {"epoch": epoch + 1, "train_loss": loss_sum / count, "val_macro_f1": val["macro_f1"]}
        )
        if initial_sha is not None:
            history[-1].update(
                checkpoint_eligible=eligible,
                closed_precision=val["per_class"][EYE_STATE[1]]["precision"],
                closed_recall=val["per_class"][EYE_STATE[1]]["recall"],
            )
        print(json.dumps(history[-1]), flush=True)
        if eligible and val["macro_f1"] > best:
            best = val["macro_f1"]
            best_epoch, stale = epoch + 1, 0
            torch.save(model.state_dict(), output / "best.pt")
            if save_state:
                best_weights = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
        (output / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
        if scheduler is not None:
            scheduler.step()
        if save_state:
            state = {
                "signature": signature,
                "next_epoch": epoch + 1,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict() if scheduler is not None else None,
                "best": best,
                "best_epoch": best_epoch,
                "stale": stale,
                "best_model": best_weights,
                "history": history,
                "rng": rng_snapshot(loaders),
            }
            temporary = output / "last.pt.tmp"
            torch.save(state, temporary)
            temporary.replace(output / "last.pt")
        if patience and stale >= patience:
            print(f"Early stopping; best validation checkpoint: epoch {best_epoch}", flush=True)
            break
    model.load_state_dict(torch.load(output / "best.pt", map_location=device, weights_only=True))
    reports = {}
    for split in ("val", "test") if evaluate_test else ("val",):
        actual, predicted, probs = predict(
            model, loaders[split], device, labels, label_key, threshold
        )
        report = classification_metrics(actual, predicted, names)
        report.update(
            {
                "split": split,
                "fast": fast,
                "dataset_scope": sorted({r["dataset"] for r in rows}),
                "task": "yawning"
                if label_key == "label_yawning"
                else "distraction"
                if label_key == "label_distraction"
                else "eye-state"
                if {r["dataset"] for r in rows} <= {"mrl", "rt_bene"}
                else "drowsiness",
            }
        )
        if threshold is not None:
            report["decision_threshold"] = threshold
        save_metrics(report, output, split)
        reports[split] = report
        with (output / f"{split}_predictions.csv").open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["label", "prediction", *[f"p_{i}" for i in labels]])
            writer.writerows(
                [labels[a], labels[p], *prob]
                for a, p, prob in zip(actual, predicted, probs, strict=True)
            )
    source = Path(__file__).resolve().parents[2] / "SOURCE_COMMIT"
    summary = {
        "training_performed": True,
        "fast": fast,
        "device": device,
        "class_ids": labels,
        "label_key": label_key,
        "model": config.get("model", "mobilenet_v3_small"),
        "test_evaluated": evaluate_test,
        "resumed_from": str(resume) if resume is not None else None,
        "training_state_saved": bool(save_state),
        "best_epoch": best_epoch,
        "unsupported_classes": [name for i, name in enumerate(taxonomy) if i not in labels],
        "train_class_counts": dict(zip(names, train_counts, strict=True)),
        "class_weights": dict(zip(names, weight_values, strict=True)),
        "source_commit": source.read_text().strip() if source.exists() else "local-unbundled",
        "python": platform.python_version(),
        "torch": torch.__version__,
        "gpu": torch.cuda.get_device_name(0) if device == "cuda" else None,
        "checkpoint_mb": (output / "best.pt").stat().st_size / 1e6,
        "splits": {
            n: {"samples": len(g), "subjects": len({r["subject_id"] for r in g})}
            for n, g in parts.items()
        },
        "macro_f1": {n: r["macro_f1"] for n, r in reports.items()},
        "limitations": [
            "Per-frame classification only; no event-level or trucking validation",
            "No in-subject comparison or unseen-driver drop computed",
        ],
    }
    if initial_sha is not None:
        summary.update(
            initial_checkpoint_sha256=initial_sha,
            mining_manifest_sha256=mining_sha,
            decision_threshold=threshold,
            epochs_completed=sum(r["epoch"] > 0 for r in history),
            selected_initial_weights=best_epoch == 0,
            selection_metric="validation macro-F1 with fixed precision/recall floors",
            selection_min_closed_precision=config.get("min_closed_precision"),
            selection_min_closed_recall=config.get("min_closed_recall"),
            hard_negative_sampling_weight=config["hard_negative_sampling_weight"],
        )
    (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (output / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    (output / "config.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
    (output / "used_splits.json").write_text(json.dumps(parts, indent=2), encoding="utf-8")
    (output / "environment.txt").write_text(
        "\n".join(
            sorted(f"{d.metadata['Name']}=={d.version}" for d in importlib.metadata.distributions())
        ),
        encoding="utf-8",
    )
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--config", type=Path, default=Path("configs/phase1.yaml"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--splits", type=Path, required=True)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--fast", action="store_true")
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--init-checkpoint", type=Path)
    parser.add_argument("--hard-negatives", type=Path)
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text())
    print(
        json.dumps(
            train(
                config,
                args.data_root,
                args.output,
                args.splits,
                args.manifest,
                args.fast,
                args.device,
                args.resume,
                args.init_checkpoint,
                args.hard_negatives,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
