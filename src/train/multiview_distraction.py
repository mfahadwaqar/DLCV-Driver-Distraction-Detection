"""Checkpointed, validation-only adaptation of the selected distraction specialist."""

import argparse
import csv
import json
import math
import platform
import shutil
import time
from collections import Counter
from pathlib import Path

import torch
import yaml
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from src.data.mrl import ImageDataset
from src.data.schema import DISTRACTION
from src.data.splits import assert_no_leakage, fingerprint
from src.eval.metrics import classification_metrics, save_metrics
from src.models.baseline import build_baseline
from src.train.bundle_layout import verify_bundle_payload
from src.train.hard_negatives import sha256
from src.train.phase1 import (
    collate_samples,
    encode_labels,
    image_transform,
    predict,
    restore_rng,
    rng_snapshot,
    seed_everything,
)

CLASS_IDS = [0, 1, 2, 3, 5]
GROUPS = ("state_farm", "3mdad_RGB1", "3mdad_RGB2")
NAMES = [DISTRACTION[i] for i in CLASS_IDS]


def inspect(bundle, roots):
    """Check metadata, real input paths and 3MDAD hashes without scoring a model."""
    bundle = Path(bundle)
    marker, _ = verify_bundle_payload(bundle)
    if sha256(Path(roots["state_farm"]) / "manifest.csv") != marker["state_farm_manifest_sha256"]:
        raise ValueError("Attached prepared State Farm manifest differs from the frozen input")
    parts = json.loads((bundle / "train_val.json").read_text())
    validate_parts(parts)
    config = json.loads((bundle / "multiview_config.json").read_text())
    sample_weights(parts["train"], config.get("sampling_group_mass"))
    counts, verified = {}, 0
    for split, rows in parts.items():
        counts[split] = {g: sum(group_name(r) == g for r in rows) for g in GROUPS}
        for row in rows:
            root = Path(roots[row["dataset"]]).resolve()
            path = (root / row["path"]).resolve()
            if not path.is_relative_to(root) or not path.is_file():
                raise ValueError(f"Missing or unsafe input image: {row['path']}")
            if row["dataset"] == "3mdad":
                if sha256(path) != row["metadata"]["sha256"]:
                    raise ValueError(f"3MDAD input hash differs: {row['path']}")
                verified += 1
                if verified == 1 or verified % 5000 == 0:
                    print(f"Verified 3MDAD training/validation inputs: {verified:,}", flush=True)
    model = build_baseline(5, False, recipe_model(config))
    model.load_state_dict(
        torch.load(bundle / "initial_distraction.pt", map_location="cpu", weights_only=True),
        strict=True,
    )
    policy = configure_retention(model, config)
    if config.get("transfer"):
        configure_transfer_epoch(model, config, 0)
    result = {
        "status": "READY",
        "counts": counts,
        "3mdad_hashes_checked": verified,
        "initial_checkpoint_loads": True,
        "training_started": False,
        "test_evaluated": False,
        "update_policy": policy,
    }
    print(json.dumps(result, indent=2), flush=True)
    return result


def group_name(row):
    if row["dataset"] == "state_farm":
        return "state_farm"
    if row["dataset"] == "3mdad" and row["metadata"].get("camera") in ("RGB1", "RGB2"):
        return "3mdad_" + row["metadata"]["camera"]
    raise ValueError("Only State Farm and the two permitted 3MDAD RGB views are allowed")


class MixedImages(Dataset):
    """Keep row order while reusing the existing image loader for each source root."""

    def __init__(self, rows, roots, transform):
        grouped, self.indices = {}, []
        for row in rows:
            group = grouped.setdefault(row["dataset"], [])
            self.indices.append((row["dataset"], len(group)))
            group.append(row)
        self.datasets = {
            key: ImageDataset(roots[key], values, transform) for key, values in grouped.items()
        }

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        key, local_index = self.indices[index]
        return self.datasets[key][local_index]


def validate_parts(parts):
    if set(parts) != {"train", "val"}:
        raise ValueError("Training input must contain train/val only; no test rows")
    assert_no_leakage(parts)
    for split, rows in parts.items():
        counts = Counter((group_name(r), r["label_distraction"]) for r in rows)
        if any(not counts[(group, label)] for group in GROUPS for label in CLASS_IDS):
            raise ValueError(f"Missing domain/class support in {split}")
        for row in rows:
            if row["label_drowsiness"] != -1 or row["label_distraction"] not in CLASS_IDS:
                raise ValueError("Unexpected task labels")


def sample_weights(rows, group_mass=None):
    counts = Counter((group_name(r), r["label_distraction"]) for r in rows)
    if group_mass is None:
        return [1.0 / counts[(group_name(r), r["label_distraction"])] for r in rows]
    if (
        set(group_mass) != set(GROUPS)
        or any(not math.isfinite(v) or v <= 0 for v in group_mass.values())
        or abs(sum(group_mass.values()) - 1) > 1e-10
    ):
        raise ValueError("Sampling group mass must be positive and sum to one across all views")
    return [
        group_mass[group_name(r)] / len(CLASS_IDS) / counts[(group_name(r), r["label_distraction"])]
        for r in rows
    ]


def configure_retention(model, config):
    """Constrain updates without changing the original specialist architecture."""
    settings = config.get("retention")
    if settings is not None:
        prefixes = settings["trainable_prefixes"]
        if prefixes != ["layer4.", "fc."] or settings["freeze_batchnorm"] is not True:
            raise ValueError("Retention v2 updates layer4/fc only and freezes batch normalization")
        if any(
            not math.isfinite(settings[k]) or settings[k] <= 0
            for k in ("distillation_weight", "temperature")
        ):
            raise ValueError("Retention loss weight and temperature must be positive")
        for name, parameter in model.named_parameters():
            parameter.requires_grad_(name.startswith(tuple(prefixes)))
        for block in model.modules():
            if isinstance(block, torch.nn.modules.batchnorm._BatchNorm):
                for parameter in block.parameters():
                    parameter.requires_grad_(False)
        if not any(p.requires_grad for p in model.parameters()):
            raise ValueError("No matching trainable last block/classifier parameters")
    return {
        "retention_enabled": settings is not None,
        "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "total_parameters": sum(p.numel() for p in model.parameters()),
        "batchnorm_statistics_frozen": settings is not None,
    }


def set_update_mode(model, config):
    model.train()
    if config.get("retention") is not None:
        for block in model.modules():
            if isinstance(block, torch.nn.modules.batchnorm._BatchNorm):
                block.eval()


def recipe_model(config):
    """Keep old recipes strict; new ImageNet transfer is explicitly versioned."""
    name = config["model"]
    settings = config.get("transfer")
    if settings is None:
        if name != "resnet18":
            raise ValueError("Legacy adaptation requires ResNet18")
    elif (
        name != "efficientnet_b0"
        or config.get("retention") is not None
        or settings.get("initialization") != "imagenet_backbone_random_five_class_head"
        or not 0 < settings["warmup_epochs"] < config["epochs"]
        or not settings["warmup_epochs"] < settings["minimum_epochs"] <= config["epochs"]
        or set(settings["reference_validation_macro_f1"]) != set(GROUPS)
        or any(not 0 <= x <= 1 for x in settings["reference_validation_macro_f1"].values())
    ):
        raise ValueError("Invalid v3 ImageNet transfer recipe")
    return name


def configure_transfer_epoch(model, config, epoch):
    """Freeze features during head warm-up, then fine-tune the entire backbone."""
    warmup = epoch < config["transfer"]["warmup_epochs"]
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(not warmup or name.startswith("classifier."))
    model.train()
    if warmup:
        model.features.eval()
    return "classifier_warmup" if warmup else "full_backbone_finetuning"


def collate_retention(batch):
    result = collate_samples(batch)
    result["state_farm_mask"] = torch.tensor([s["dataset"] == "state_farm" for s in batch])
    return result


def distillation_loss(student_logits, images, state_farm_mask, teacher, temperature):
    """Use teacher outputs on original-source training examples only."""
    mask = state_farm_mask.to(images.device)
    if not mask.any():
        return student_logits.sum() * 0
    with torch.no_grad():
        targets = (teacher(images[mask]) / temperature).softmax(1)
    return (
        torch.nn.functional.kl_div(
            (student_logits[mask] / temperature).log_softmax(1),
            targets,
            reduction="batchmean",
        )
        * temperature**2
    )


def score_groups(truth, predictions, rows):
    if len(truth) != len(rows):
        raise ValueError("Validation order/length differs")
    result = {"all": classification_metrics(truth, predictions, NAMES)}
    for group in GROUPS:
        indices = [i for i, row in enumerate(rows) if group_name(row) == group]
        result[group] = classification_metrics(
            [truth[i] for i in indices], [predictions[i] for i in indices], NAMES
        )
    for name, report in result.items():
        indices = (
            range(len(rows))
            if name == "all"
            else [i for i, row in enumerate(rows) if group_name(row) == name]
        )
        report["accuracy"] = sum(truth[i] == predictions[i] for i in indices) / report["samples"]
    return result


def objective(reports):
    return sum(reports[g]["macro_f1"] for g in GROUPS) / len(GROUPS)


def eligible(reports, initial, config):
    return all(
        reports[g]["macro_f1"] + 1e-12 >= initial[g]["macro_f1"] - config["max_validation_drop"][g]
        for g in GROUPS
    )


def save_atomic(value, path):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(value, temporary)
    temporary.replace(path)


def train(bundle, roots, output, device="cuda", resume=None, stop_after_epoch=None):
    bundle, output = Path(bundle), Path(output)
    marker, _ = verify_bundle_payload(bundle)
    config = json.loads((bundle / "multiview_config.json").read_text())
    if config["class_ids"] != CLASS_IDS or config["evaluate_test"] is not False:
        raise ValueError("Unexpected taxonomy or test evaluation request")
    model_name = recipe_model(config)
    transfer = config.get("transfer") is not None
    if stop_after_epoch is not None and not 1 <= stop_after_epoch <= config["epochs"]:
        raise ValueError("stop_after_epoch must be within the configured schedule")
    if config["label_key"] != "label_distraction":
        raise ValueError("This recipe trains distraction only")
    parent = bundle / "initial_distraction.pt"
    if sha256(parent) != config["initial_checkpoint_sha256"]:
        raise ValueError("Wrong initial specialist checkpoint")
    parts = json.loads((bundle / "train_val.json").read_text())
    validate_parts(parts)
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Select a Kaggle GPU and reconnect before training")
    if output.exists() and any(output.iterdir()):
        raise ValueError("Use a fresh output folder; previous runs are preserved")
    seed_everything(config["seed"])
    output.mkdir(parents=True, exist_ok=True)
    loaders = {}
    for split in ("train", "val"):
        generator = torch.Generator().manual_seed(config["seed"])
        rows = parts[split]
        sampler = (
            WeightedRandomSampler(
                sample_weights(rows, config.get("sampling_group_mass")),
                len(rows),
                replacement=True,
                generator=generator,
            )
            if split == "train"
            else None
        )
        loaders[split] = DataLoader(
            MixedImages(
                rows, roots, image_transform(config["image_size"], split == "train", "driver")
            ),
            batch_size=config["batch_size"],
            sampler=sampler,
            num_workers=config["num_workers"],
            collate_fn=collate_retention
            if config.get("retention") is not None
            else collate_samples,
            generator=generator,
            pin_memory=device == "cuda",
        )
    model = build_baseline(5, False, model_name).to(device)
    model.load_state_dict(torch.load(parent, map_location=device, weights_only=True))
    policy = configure_retention(model, config)
    print(json.dumps({"update_policy": policy}), flush=True)
    teacher = None
    settings = config.get("retention")
    if settings is not None:
        teacher = build_baseline(5, False, "resnet18").to(device)
        teacher.load_state_dict(torch.load(parent, map_location=device, weights_only=True))
        teacher.requires_grad_(False)
        teacher.eval()
    parameters = [p for p in model.parameters() if p.requires_grad]
    if config.get("transfer"):
        parameters = [
            {"params": list(model.features.parameters()), "lr": config["learning_rate"]},
            {
                "params": list(model.classifier.parameters()),
                "lr": config["transfer"]["classifier_learning_rate"],
            },
        ]
    optimizer = torch.optim.AdamW(
        parameters,
        lr=config["learning_rate"],
        weight_decay=config["weight_decay"],
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config["epochs"])
    signature = {
        "config": config,
        "data": fingerprint(parts["train"] + parts["val"]),
        "payload": marker["payload_sha256"],
    }
    start, stale, best_epoch, history = 0, 0, 0, []
    candidate_score, candidate_epoch, candidate_model, learning_stale = -math.inf, 0, None, 0
    if resume:
        state = torch.load(resume, map_location="cpu", weights_only=True)
        if state["signature"] != signature:
            raise ValueError("Resume source/config/data differ from the original run")
        start, stale = state["next_epoch"], state["stale"]
        if transfer:
            if state.get("checkpoint_policy") != "candidate_and_eligible_v1":
                raise ValueError(
                    "Legacy checkpoint lacks saved best-candidate weights; recover separately"
                )
            candidate_score, candidate_epoch = state["candidate_score"], state["candidate_epoch"]
            candidate_model, learning_stale = state["candidate_model"], state["learning_stale"]
        stop_stale = learning_stale if transfer else stale
        if start >= config["epochs"] or (
            stop_stale >= config["patience"]
            and start >= config.get("transfer", {}).get("minimum_epochs", 0)
        ):
            raise ValueError("This saved schedule already completed")
        if stop_after_epoch is not None and start >= stop_after_epoch:
            raise ValueError("Resume must advance beyond the saved epoch")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        initial, best, best_epoch = state["initial"], state["best"], state["best_epoch"]
        history, best_model = state["history"], state["best_model"]
        restore_rng(state["rng"], loaders)
        if not transfer or best_epoch > 0:
            save_atomic(best_model, output / "best.pt")
        if transfer:
            (output / "candidate").mkdir()
            save_atomic(candidate_model, output / "candidate/best.pt")
    else:
        print("Scoring starting specialist on validation only...", flush=True)
        truth, pred, _ = predict(model, loaders["val"], device, CLASS_IDS, "label_distraction")
        initial = score_groups(truth, pred, parts["val"])
        reference = config.get("transfer", {}).get("reference_validation_macro_f1")
        best = (
            objective({g: {"macro_f1": reference[g]} for g in GROUPS})
            if reference
            else objective(initial)
        )
        best_model = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if not transfer:
            shutil.copy2(parent, output / "best.pt")
        history.append(
            {
                "epoch": 0,
                "selection_score": objective(initial),
                "eligible": False if reference else True,
                "validation": {g: initial[g]["macro_f1"] for g in GROUPS},
            }
        )
    for name, report in initial.items():
        save_metrics(report, output, "initial_val_" + name)
    (output / "config.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
    if transfer:
        (output / "candidate").mkdir(exist_ok=True)
        (output / "candidate/config.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
    (output / "used_train_val.json").write_text(json.dumps(parts, indent=2), encoding="utf-8")
    print(json.dumps(history[-1]), flush=True)
    reference = config.get("transfer", {}).get("reference_validation_macro_f1")
    guard_reference = {g: {"macro_f1": reference[g]} for g in GROUPS} if reference else initial
    for epoch in range(start, config["epochs"]):
        set_update_mode(model, config)
        stage = configure_transfer_epoch(model, config, epoch) if config.get("transfer") else None
        started, loss_sum, count = time.perf_counter(), 0.0, 0
        ce_sum, kd_sum = 0.0, 0.0
        for step, batch in enumerate(loaders["train"], 1):
            optimizer.zero_grad(set_to_none=True)
            labels = encode_labels(batch["label_distraction"], CLASS_IDS).to(device)
            images = batch["image"].to(device)
            logits = model(images)
            ce = torch.nn.functional.cross_entropy(logits, labels)
            loss = ce
            if teacher is not None:
                kd = distillation_loss(
                    logits, images, batch["state_farm_mask"], teacher, settings["temperature"]
                )
                loss = ce + settings["distillation_weight"] * kd
                ce_sum += ce.item() * len(labels)
                kd_sum += kd.item() * len(labels)
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * len(labels)
            count += len(labels)
            if step == 1 or step % 50 == 0 or step == len(loaders["train"]):
                print(
                    json.dumps(
                        {
                            "epoch": epoch + 1,
                            "batch": step,
                            "batches": len(loaders["train"]),
                            "seconds": round(time.perf_counter() - started, 1),
                        }
                    ),
                    flush=True,
                )
        truth, pred, _ = predict(model, loaders["val"], device, CLASS_IDS, "label_distraction")
        reports = score_groups(truth, pred, parts["val"])
        candidate, allowed = objective(reports), eligible(reports, guard_reference, config)
        if transfer:
            trained_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            (output / "epochs").mkdir(exist_ok=True)
            save_atomic(trained_state, output / "epochs" / f"epoch_{epoch + 1:03d}.pt")
            if candidate > candidate_score + 1e-8:
                candidate_score, candidate_epoch, learning_stale = candidate, epoch + 1, 0
                candidate_model = trained_state
                save_atomic(candidate_model, output / "candidate/best.pt")
            else:
                learning_stale += 1
        if allowed and candidate > best + 1e-8:
            best, best_epoch, stale = candidate, epoch + 1, 0
            best_model = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            save_atomic(best_model, output / "best.pt")
        else:
            stale += 1
        history.append(
            {
                "epoch": epoch + 1,
                "train_loss": loss_sum / count,
                "selection_score": candidate,
                "eligible": allowed,
                "validation": {g: reports[g]["macro_f1"] for g in GROUPS},
                "seconds": round(time.perf_counter() - started, 1),
            }
        )
        if teacher is not None:
            history[-1].update(cross_entropy=ce_sum / count, distillation=kd_sum / count)
        if stage:
            history[-1]["stage"] = stage
            history[-1]["learning_stale"] = learning_stale
        print(json.dumps(history[-1]), flush=True)
        scheduler.step()
        save_atomic(
            {
                "signature": signature,
                "next_epoch": epoch + 1,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "initial": initial,
                "best": best,
                "best_epoch": best_epoch,
                "stale": stale,
                "history": history,
                "best_model": best_model,
                "rng": rng_snapshot(loaders),
                **(
                    {
                        "checkpoint_policy": "candidate_and_eligible_v1",
                        "candidate_score": candidate_score,
                        "candidate_epoch": candidate_epoch,
                        "candidate_model": candidate_model,
                        "learning_stale": learning_stale,
                    }
                    if transfer
                    else {}
                ),
            },
            output / "last.pt",
        )
        (output / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
        if stop_after_epoch is not None and epoch + 1 >= stop_after_epoch:
            print(
                "Requested epoch limit reached; saved state can continue this schedule.", flush=True
            )
            break
        if (learning_stale if transfer else stale) >= config[
            "patience"
        ] and epoch + 1 >= config.get("transfer", {}).get("minimum_epochs", 0):
            print("Early stopping; saved best/last checkpoints are available.", flush=True)
            break
    report_path = output / "best.pt"
    if transfer and best_epoch == 0:
        report_path = output / "candidate/best.pt"
    report_epoch = candidate_epoch if transfer and best_epoch == 0 else best_epoch
    model.load_state_dict(torch.load(report_path, map_location=device, weights_only=True))
    truth, pred, probabilities = predict(
        model, loaders["val"], device, CLASS_IDS, "label_distraction"
    )
    final = score_groups(truth, pred, parts["val"])
    for name, report in final.items():
        save_metrics(report, output, "val_" + name)
    with (output / "val_predictions.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "dataset",
                "subject_id",
                "path",
                "view",
                "label",
                "prediction",
                *[f"p_{i}" for i in CLASS_IDS],
            ]
        )
        for row, actual, predicted, probs in zip(
            parts["val"], truth, pred, probabilities, strict=True
        ):
            writer.writerow(
                [
                    row["dataset"],
                    row["subject_id"],
                    row["path"],
                    group_name(row),
                    CLASS_IDS[actual],
                    CLASS_IDS[predicted],
                    *probs,
                ]
            )
    summary = {
        "training_performed": True,
        "model": model_name,
        "class_ids": CLASS_IDS,
        "label_key": "label_distraction",
        "device": device,
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "gpu": torch.cuda.get_device_name(0) if device == "cuda" else None,
        "epochs_completed": len(history) - 1,
        "best_epoch": report_epoch,
        "selected_initial_weights": best_epoch == 0 and not transfer,
        "test_evaluated": False,
        "initial_checkpoint_sha256": sha256(parent),
        "selected_checkpoint_sha256": sha256(report_path),
        "selection": "mean of three validation-group macro-F1 scores with retention floors",
        "initial_validation": {g: initial[g]["macro_f1"] for g in GROUPS},
        "final_validation": {g: final[g]["macro_f1"] for g in GROUPS},
        "limitations": config["limitations"],
        "update_policy": policy,
        "sampling_group_mass": config.get("sampling_group_mass"),
    }
    if config.get("transfer"):
        summary.update(
            transfer=config["transfer"],
            reference_validation=reference,
            candidate_accepted=best_epoch > 0,
            initialization_is_deployable=False,
            checkpoint_policy="candidate_and_eligible_v1",
            report_checkpoint=str(report_path.relative_to(output)),
            report_role="promotion_eligible" if best_epoch > 0 else "unapproved_trained_candidate",
            best_candidate_epoch=candidate_epoch,
            best_candidate_score=candidate_score,
            best_eligible_epoch=best_epoch or None,
            requested_stop_after_epoch=stop_after_epoch,
            learning_stale=learning_stale,
        )
    (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--state-farm-root", type=Path, required=True)
    parser.add_argument("--mdad-root", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--inspect", action="store_true")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--stop-after-epoch", type=int)
    args = parser.parse_args()
    roots = {"state_farm": args.state_farm_root, "3mdad": args.mdad_root}
    if args.inspect:
        inspect(args.bundle, roots)
    else:
        if args.output is None:
            parser.error("--output is required for training")
        print(
            json.dumps(
                train(
                    args.bundle, roots, args.output, args.device, args.resume, args.stop_after_epoch
                ),
                indent=2,
            ),
            flush=True,
        )
