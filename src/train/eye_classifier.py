"""Frozen eye features and two predefined classifier-only validation experiments."""

import argparse
import copy
import csv
import hashlib
import json
import platform
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

from scripts.analyze_eye_validation_thresholds import score_at, select_threshold, threshold_curve
from src.data.manifest import load_manifest
from src.data.mrl import ImageDataset
from src.data.schema import EYE_STATE
from src.data.splits import fingerprint, saved_splits
from src.eval.metrics import classification_metrics, save_metrics
from src.models.baseline import build_baseline
from src.train.hard_negatives import sha256
from src.train.phase1 import (
    collate_samples,
    image_transform,
    restore_rng,
    rng_snapshot,
    seed_everything,
    training_class_weights,
)


def read(path):
    return json.loads(Path(path).read_text())


def atomic_json(path, value):
    temporary = Path(str(path) + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def tensor_digest(values):
    digest = hashlib.sha256()
    for name, tensor in sorted(values.items()):
        digest.update(name.encode())
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def backbone_digest(model):
    return tensor_digest(
        {k: v for k, v in model.state_dict().items() if not k.startswith("classifier.")}
    )


def inputs(root, manifest, splits, checkpoint, config):
    if config["task"] != "eye-state" or config["class_ids"] != [0, 1]:
        raise ValueError("Explicit binary eye-state configuration required")
    if sha256(checkpoint) != config["initial_checkpoint_sha256"]:
        raise ValueError("Original checkpoint SHA-256 differs")
    rows = load_manifest(manifest)
    if {r["dataset"] for r in rows} != {"rt_bene"}:
        raise ValueError("Only original RT-BENE eye labels are allowed")
    parts = saved_splits(rows, Path(splits), config["seed"], config["split_fractions"])
    if any({r["label_drowsiness"] for r in parts[s]} != {0, 1} for s in ("train", "val")):
        raise ValueError("Both eye classes required in training and validation")
    signature = {
        "checkpoint_sha256": sha256(checkpoint),
        "manifest_sha256": sha256(manifest),
        "splits_sha256": sha256(splits),
        "config": config,
        "membership": {s: fingerprint(parts[s]) for s in ("train", "val")},
        "source_identity": (
            (Path(__file__).resolve().parents[2] / "SOURCE_COMMIT").read_text().strip()
            if (Path(__file__).resolve().parents[2] / "SOURCE_COMMIT").is_file()
            else sha256(__file__)
        ),
    }
    return parts, signature


def load_parent(checkpoint, config, device):
    model = build_baseline(2, False, config["model"])
    model.load_state_dict(
        torch.load(checkpoint, map_location="cpu", weights_only=True), strict=True
    )
    return model.to(device).eval().requires_grad_(False)


def cache_features(root, manifest, splits, checkpoint, config, output, device="cuda"):
    parts, signature = inputs(root, manifest, splits, checkpoint, config)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    progress_path = output / "progress.json"
    if progress_path.exists():
        progress = read(progress_path)
        if progress["signature"] != signature:
            raise ValueError("Existing cache belongs to different inputs; preserve it")
    else:
        if any(output.iterdir()):
            raise ValueError("Unexpected files in new cache directory")
        progress = {"signature": signature, "chunks": {"train": [], "val": []}}
        atomic_json(progress_path, progress)
    seed_everything(config["seed"])
    model = load_parent(checkpoint, config, device)
    frozen = backbone_digest(model)
    for split in ("train", "val"):
        rows = parts[split]
        path = output / f"{split}_features.npy"
        shape = (len(rows), config["feature_dim"])
        features = np.lib.format.open_memmap(
            path, mode="r+" if path.exists() else "w+", dtype=np.float32, shape=shape
        )
        if features.shape != shape or features.dtype != np.float32:
            raise ValueError("Cache shape/dtype differs")
        committed = 0
        for chunk in progress["chunks"][split]:
            if (
                chunk["start"] != committed
                or chunk["stop"] > len(rows)
                or hashlib.sha256(features[committed : chunk["stop"]].tobytes()).hexdigest()
                != chunk["sha256"]
            ):
                raise ValueError("Committed feature-cache chunk is damaged")
            committed = chunk["stop"]
        print(f"CACHE {split}: {committed:,}/{len(rows):,} committed", flush=True)
        loader = DataLoader(
            ImageDataset(root, rows[committed:], image_transform(config["image_size"])),
            batch_size=config["batch_size"],
            num_workers=config["num_workers"],
            collate_fn=collate_samples,
            shuffle=False,
        )
        cursor, start = committed, committed
        with torch.inference_mode():
            for step, batch in enumerate(loader, 1):
                values = model.avgpool(model.features(batch["image"].to(device))).flatten(1)
                array = values.cpu().numpy()
                if array.shape[1] != shape[1] or not np.isfinite(array).all():
                    raise ValueError("Invalid frozen features")
                features[cursor : cursor + len(array)] = array
                cursor += len(array)
                if step % config["cache_commit_batches"] == 0 or step == len(loader):
                    features.flush()
                    progress["chunks"][split].append(
                        {
                            "start": start,
                            "stop": cursor,
                            "sha256": hashlib.sha256(features[start:cursor].tobytes()).hexdigest(),
                        }
                    )
                    atomic_json(progress_path, progress)
                    start = cursor
                    print(f"CACHE {split}: {cursor:,}/{len(rows):,} committed", flush=True)
                elif step == 1:
                    print(f"CACHE {split}: first batch read; {cursor:,} processed", flush=True)
        del features
    if backbone_digest(model) != frozen:
        raise ValueError("Frozen backbone/BatchNorm changed during extraction")
    metadata = {
        "signature": signature,
        "backbone_sha256": frozen,
        "feature_files_sha256": {s: sha256(output / f"{s}_features.npy") for s in ("train", "val")},
        "samples": {s: len(parts[s]) for s in ("train", "val")},
        "test_images_opened": False,
        "augmentation": "deterministic evaluation transform only",
    }
    atomic_json(output / "cache_manifest.json", metadata)
    print("FEATURE CACHE COMPLETE; both classifier variants will reuse it.", flush=True)
    return metadata


def eligible_point(truth, scores, config):
    curve = threshold_curve(truth, scores)
    allowed = [
        p
        for p in curve
        if p["precision"] + 1e-12 >= config["min_closed_precision"]
        and p["recall"] + 1e-12 >= config["min_closed_recall"]
    ]
    return select_threshold(allowed) if allowed else None


def probabilities(head, features):
    head.eval()
    with torch.inference_mode():
        return head(features).softmax(1)[:, 1].cpu().tolist()


def train_heads(root, manifest, splits, checkpoint, config, cache, output, device="cuda"):
    parts, signature = inputs(root, manifest, splits, checkpoint, config)
    cache, output = Path(cache), Path(output)
    metadata = read(cache / "cache_manifest.json")
    if metadata["signature"] != signature or config["variants"] != ["equal", "existing"]:
        raise ValueError("Cache inputs or predeclared variants differ")
    for split, expected in metadata["feature_files_sha256"].items():
        if split not in ("train", "val") or sha256(cache / f"{split}_features.npy") != expected:
            raise ValueError("Frozen cache SHA-256 mismatch")
    output.mkdir(parents=True, exist_ok=True)
    plan_path = output / "fit_plan.json"
    if plan_path.exists():
        if read(plan_path) != signature:
            raise ValueError("Existing classifier run has different inputs")
    elif any(output.iterdir()):
        raise ValueError("Unexpected classifier output directory contents")
    else:
        atomic_json(plan_path, signature)
    seed_everything(config["seed"])
    parent = load_parent(checkpoint, config, "cpu")
    frozen = backbone_digest(parent)
    if frozen != metadata["backbone_sha256"]:
        raise ValueError("Cached feature extractor differs from the original model")
    values = {
        s: torch.from_numpy(np.load(cache / f"{s}_features.npy")).to(device)
        for s in ("train", "val")
    }
    labels = {
        s: torch.tensor([r["label_drowsiness"] for r in parts[s]], device=device)
        for s in ("train", "val")
    }
    truth = labels["val"].cpu().tolist()
    original = copy.deepcopy(parent.classifier).to(device)
    base_scores = probabilities(original, values["val"])
    baseline = score_at(truth, base_scores, config["original_cutoff"])
    if not np.isclose(baseline["macro_f1"], config["expected_parent_macro_f1"], atol=1e-10, rtol=0):
        raise ValueError("Cached original-head validation does not reproduce the pinned baseline")
    if (
        baseline["precision"] + 1e-12 < config["min_closed_precision"]
        or baseline["recall"] + 1e-12 < config["min_closed_recall"]
    ):
        raise ValueError("Original fallback does not meet the predeclared selection floors")
    winner = {"variant": "parent", "epoch": 0, "metrics": baseline}
    winner_head = copy.deepcopy(original).cpu().state_dict()
    variants = {}
    for variant in config["variants"]:
        seed_everything(config["seed"])
        folder = output / variant
        folder.mkdir(exist_ok=True)
        head = copy.deepcopy(original).to(device).requires_grad_(True)
        optimizer = torch.optim.AdamW(
            head.parameters(), lr=config["learning_rate"], weight_decay=config["weight_decay"]
        )
        weight = (
            torch.ones(2, device=device)
            if variant == "equal"
            else training_class_weights(parts["train"], [0, 1], device)[2]
        )
        history, start, stale, epoch_best, best = [], 0, 0, 0, baseline
        best_head = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}
        state_path = folder / "last.pt"
        if state_path.exists():
            state = torch.load(state_path, map_location="cpu", weights_only=True)
            if state["signature"] != signature or state["variant"] != variant:
                raise ValueError("Classifier resume state differs")
            head.load_state_dict(state["head"])
            optimizer.load_state_dict(state["optimizer"])
            start, stale = state["next_epoch"], state["stale"]
            best, epoch_best, best_head = state["best"], state["best_epoch"], state["best_head"]
            history = state["history"]
            restore_rng(state["rng"], {})
        for epoch in range(start, config["epochs"]):
            if stale >= config["early_stopping_patience"]:
                break
            head.train()
            permutation = torch.randperm(len(parts["train"]), device=device)
            for indices in permutation.split(config["head_batch_size"]):
                optimizer.zero_grad(set_to_none=True)
                loss = torch.nn.functional.cross_entropy(
                    head(values["train"][indices]), labels["train"][indices], weight=weight
                )
                loss.backward()
                optimizer.step()
            scores = probabilities(head, values["val"])
            point = eligible_point(truth, scores, config)
            improved = point is not None and point["macro_f1"] > best["macro_f1"]
            if improved:
                best, epoch_best, stale = point, epoch + 1, 0
                best_head = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}
            else:
                stale += 1
            history.append(
                {
                    "epoch": epoch + 1,
                    "eligible": point is not None,
                    "best_eligible_point": point,
                    "improved": improved,
                }
            )
            print(json.dumps({"variant": variant, **history[-1]}), flush=True)
            temporary = folder / "last.pt.tmp"
            torch.save(
                {
                    "signature": signature,
                    "variant": variant,
                    "next_epoch": epoch + 1,
                    "stale": stale,
                    "head": head.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "best": best,
                    "best_epoch": epoch_best,
                    "best_head": best_head,
                    "history": history,
                    "rng": rng_snapshot({}),
                },
                temporary,
            )
            temporary.replace(state_path)
            atomic_json(folder / "history.json", history)
        selected = copy.deepcopy(parent)
        selected.classifier.load_state_dict(best_head)
        if backbone_digest(selected) != frozen or any(p.requires_grad for p in parent.parameters()):
            raise ValueError("Original feature extractor was modified")
        torch.save(selected.state_dict(), folder / "best.pt")
        head.load_state_dict(best_head)
        scores = probabilities(head, values["val"])
        predicted = [int(p > best["threshold"]) for p in scores]
        report = classification_metrics(truth, predicted, EYE_STATE)
        report.update(
            task="eye-state",
            split="val",
            fast=False,
            dataset_scope=["rt_bene"],
            decision_threshold=best["threshold"],
        )
        save_metrics(report, folder, "val")
        with (folder / "val_predictions.csv").open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["path", "subject_id", "label", "prediction", "p_0", "p_1"])
            writer.writerows(
                (r["path"], r["subject_id"], y, pred, 1 - p, p)
                for r, y, pred, p in zip(parts["val"], truth, predicted, scores, strict=True)
            )
        summary = {
            "variant": variant,
            "best_epoch": epoch_best,
            "epochs_completed": len(history),
            "class_weights": weight.cpu().tolist(),
            "selected_metrics": best,
            "backbone_unchanged": True,
            "checkpoint_sha256": sha256(folder / "best.pt"),
        }
        atomic_json(folder / "summary.json", summary)
        variants[variant] = summary
        if best["macro_f1"] > winner["metrics"]["macro_f1"]:
            winner = {"variant": variant, "epoch": epoch_best, "metrics": best}
            winner_head = best_head
    parent.classifier.load_state_dict(winner_head)
    if backbone_digest(parent) != frozen:
        raise ValueError("Selected model backbone differs")
    torch.save(parent.state_dict(), output / "best.pt")
    atomic_json(output / "used_splits.json", parts)
    atomic_json(output / "config.json", config)
    result = {
        "selection": winner,
        "baseline_validation": baseline,
        "variants": variants,
        "backbone_unchanged": True,
        "batchnorm_frozen": True,
        "test_evaluated": False,
        "active_local_selection_changed": False,
        "checkpoint_sha256": sha256(output / "best.pt"),
        "cache_manifest_sha256": sha256(cache / "cache_manifest.json"),
        "source_identity": signature["source_identity"],
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "gpu": torch.cuda.get_device_name(0) if device == "cuda" else None,
        "limitations": [
            "Two repeatedly used validation drivers; fitted threshold scores are optimistic",
            "Feature cache uses deterministic images without online augmentation",
            "No independent test or full drowsiness/temporal evaluation",
        ],
    }
    atomic_json(output / "summary.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["cache", "fit"])
    for name in ("data-root", "manifest", "splits", "checkpoint", "config", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text())
    if args.stage == "cache":
        result = cache_features(
            args.data_root,
            args.manifest,
            args.splits,
            args.checkpoint,
            config,
            args.output,
            args.device,
        )
    else:
        if args.cache is None:
            parser.error("fit requires --cache")
        result = train_heads(
            args.data_root,
            args.manifest,
            args.splits,
            args.checkpoint,
            config,
            args.cache,
            args.output,
            args.device,
        )
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
