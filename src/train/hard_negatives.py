"""Mine difficult open-eye examples from fixed training drivers only."""

import argparse
import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path

import torch
import yaml
from torch.utils.data import DataLoader

from src.data.manifest import load_manifest
from src.data.mrl import ImageDataset
from src.data.splits import fingerprint, saved_splits
from src.models.baseline import build_baseline


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def select_open_examples(rows, probabilities, fraction=0.05):
    if len(rows) != len(probabilities) or not 0 < fraction <= 1:
        raise ValueError("Paired training rows/scores and a fraction in (0,1] required")
    by_driver = defaultdict(list)
    for row, probability in zip(rows, probabilities, strict=True):
        if row["dataset"] != "rt_bene" or row["label_drowsiness"] not in (0, 1):
            raise ValueError("Expected supervised RT-BENE training eyes")
        if not math.isfinite(probability) or not 0 <= probability <= 1:
            raise ValueError("Invalid mining probability")
        if row["label_drowsiness"] == 0:
            by_driver[row["subject_id"]].append((probability, row["path"]))
    selected, coverage = set(), {}
    for driver, candidates in sorted(by_driver.items()):
        candidates.sort(key=lambda pair: (-pair[0], pair[1]))
        top_count = max(1, math.ceil(len(candidates) * fraction))
        hard = {path for probability, path in candidates if probability > 0.5}
        hard.update(path for _, path in candidates[:top_count])
        selected.update(hard)
        coverage[driver] = {
            "open_images": len(candidates),
            "false_closed_at_0_5": sum(p > 0.5 for p, _ in candidates),
            "top_fraction_count": top_count,
            "selected_hard_open": len(hard),
        }
    return sorted(selected), coverage


def sampling_weights(rows, mining_path, checkpoint_sha, multiplier=3.0):
    mining = json.loads(Path(mining_path).read_text())
    if (
        mining["split"] != "train"
        or mining["dataset"] != "rt_bene"
        or mining["checkpoint_sha256"] != checkpoint_sha
        or mining["training_fingerprint"] != fingerprint(rows)
        or mining["prediction_count"] != len(rows)
    ):
        raise ValueError("Hard-negative manifest does not match this checkpoint/training split")
    paths = mining["hard_negative_paths"]
    selected = set(paths)
    allowed = {r["path"] for r in rows if r["label_drowsiness"] == 0 and r["dataset"] == "rt_bene"}
    if not selected or len(selected) != len(paths) or not selected <= allowed:
        raise ValueError("Hard negatives must be distinct open-eye training examples only")
    if not math.isfinite(multiplier) or multiplier <= 1:
        raise ValueError("Hard-negative sampling multiplier must exceed one")
    return [float(multiplier) if r["path"] in selected else 1.0 for r in rows]


def mine(root, manifest, splits, checkpoint, config, output, device="cuda"):
    # Imported lazily: phase1 reuses sampling_weights without a circular module import.
    from src.train.phase1 import collate_samples, image_transform, seed_everything

    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise ValueError("Preserve previous mining results; choose an empty output folder")
    if config.get("task") != "eye-state" or config.get("class_ids") != [0, 1]:
        raise ValueError("This miner requires the binary eye-state recipe")
    if sha256(checkpoint) != config["initial_checkpoint_sha256"]:
        raise ValueError("Initial checkpoint SHA-256 mismatch")
    rows = load_manifest(manifest)
    if {r["dataset"] for r in rows} != {"rt_bene"}:
        raise ValueError("RT-BENE is the only mining source")
    parts = saved_splits(rows, Path(splits), config["seed"], config["split_fractions"])
    training = parts["train"]
    seed_everything(config["seed"])
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Enable a Kaggle GPU for mining")
    model = build_baseline(2, False, config["model"]).to(device).eval()
    model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
    loader = DataLoader(
        ImageDataset(root, training, image_transform(config["image_size"])),
        batch_size=config["batch_size"],
        num_workers=config["num_workers"],
        shuffle=False,
        collate_fn=collate_samples,
        generator=torch.Generator().manual_seed(config["seed"]),
    )
    probabilities = []
    with torch.inference_mode():
        for step, batch in enumerate(loader, 1):
            probabilities.extend(model(batch["image"].to(device)).softmax(1)[:, 1].cpu().tolist())
            if step == 1 or step % 50 == 0 or step == len(loader):
                print(f"Mining training eyes: {len(probabilities):,}/{len(training):,}", flush=True)
    if len(probabilities) != len(training):
        raise ValueError("Incomplete training-only mining")
    hard, coverage = select_open_examples(
        training, probabilities, config["mining_top_open_fraction"]
    )
    if sha256(checkpoint) != config["initial_checkpoint_sha256"]:
        raise ValueError("Checkpoint changed during mining")
    result = {
        "dataset": "rt_bene",
        "split": "train",
        "training_fingerprint": fingerprint(training),
        "checkpoint_sha256": sha256(checkpoint),
        "prediction_count": len(probabilities),
        "hard_negative_paths": hard,
        "hard_negative_count": len(hard),
        "per_driver": coverage,
        "rule": "training open-eye errors at 0.5 plus top score tail per training driver",
        "top_open_fraction_per_driver": config["mining_top_open_fraction"],
        "validation_or_test_images_opened": False,
    }
    output.mkdir(parents=True, exist_ok=True)
    (output / "mining_manifest.json").write_text(json.dumps(result, indent=2) + "\n")
    selected = set(hard)
    with (output / "train_predictions.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["path", "subject_id", "label", "p_closed", "hard_open_selected"])
        for row, probability in zip(training, probabilities, strict=True):
            writer.writerow(
                [
                    row["path"],
                    row["subject_id"],
                    row["label_drowsiness"],
                    probability,
                    row["path"] in selected,
                ]
            )
    print(
        json.dumps(
            {
                "mining_complete": True,
                "training_images": len(training),
                "hard_open_examples": len(hard),
            }
        ),
        flush=True,
    )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data-root", "manifest", "splits", "checkpoint", "config", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text())
    mine(
        args.data_root,
        args.manifest,
        args.splits,
        args.checkpoint,
        config,
        args.output,
        args.device,
    )


if __name__ == "__main__":
    main()
