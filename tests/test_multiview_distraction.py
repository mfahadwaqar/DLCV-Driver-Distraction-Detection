"""Guard the new experiment's partition and validation-selection boundaries."""

import copy
import hashlib
import json
from pathlib import Path

import pytest
import torch
from PIL import Image

from src.train import multiview_distraction as module
from src.train.multiview_distraction import (
    CLASS_IDS,
    GROUPS,
    eligible,
    group_name,
    objective,
    sample_weights,
    score_groups,
    validate_parts,
)


def parts():
    result = {"train": [], "val": []}
    for split in result:
        for group in GROUPS:
            for label in CLASS_IDS:
                dataset = "state_farm" if group == "state_farm" else "3mdad"
                camera = None if dataset == "state_farm" else group.split("_")[1]
                result[split].append(
                    {
                        "path": f"{group}/{split}/{label}.jpg",
                        "subject_id": f"{dataset}:{split}",
                        "dataset": dataset,
                        "label_distraction": label,
                        "label_drowsiness": -1,
                        "metadata": {"camera": camera},
                    }
                )
    return result


def test_disjoint_parts_and_forbidden_test_or_dataset():
    rows = parts()
    validate_parts(rows)
    with pytest.raises(ValueError, match="train/val only"):
        validate_parts({**rows, "test": []})
    with pytest.raises(ValueError, match="Only State Farm"):
        group_name({"dataset": "dmd", "metadata": {}})
    rows["val"][0]["subject_id"] = rows["train"][0]["subject_id"]
    with pytest.raises(ValueError, match="leakage"):
        validate_parts(rows)


def test_sampler_gives_equal_mass_to_each_domain_class():
    rows = parts()["train"]
    duplicate = copy.deepcopy(rows[0])
    duplicate["path"] = "different.jpg"
    rows.append(duplicate)
    weights = sample_weights(rows)
    mass = {}
    for row, weight in zip(rows, weights, strict=True):
        key = (group_name(row), row["label_distraction"])
        mass[key] = mass.get(key, 0) + weight
    assert len(mass) == 15
    assert all(value == pytest.approx(1) for value in mass.values())


def test_group_metrics_and_retention_reject_an_aggregate_only_gain():
    rows = parts()["val"]
    truth = [CLASS_IDS.index(r["label_distraction"]) for r in rows]
    reports = score_groups(truth, truth, rows)
    assert all(r["macro_f1"] == 1 for r in reports.values())
    assert all(reports[g]["samples"] == 5 for g in GROUPS)
    baseline = {g: {"macro_f1": 0.8} for g in GROUPS}
    candidate = {g: {"macro_f1": 0.95} for g in GROUPS}
    candidate["state_farm"]["macro_f1"] = 0.75
    assert objective(candidate) > objective(baseline)
    config = {"max_validation_drop": dict.fromkeys(GROUPS, 0.03)}
    assert not eligible(candidate, baseline, config)
    candidate["state_farm"]["macro_f1"] = 0.79
    assert eligible(candidate, baseline, config)


def test_reviewed_drivers_are_reserved_and_camera_views_stay_together(tmp_path, monkeypatch):
    from scripts import build_3mdad_training as builder

    monkeypatch.setattr(builder, "ROOT", tmp_path)
    reservation = tmp_path / "data/3mdad/metadata/reviewed_training_drivers.json"
    reservation.parent.mkdir(parents=True)
    reservation.write_text(json.dumps({"reviewed_subject_ids": ["3mdad:S1", "3mdad:S2"]}))
    rows = [
        {"subject_id": f"3mdad:S{driver}", "dataset": "3mdad", "path": f"RGB{camera}/S{driver}.jpg"}
        for driver in range(1, 51)
        for camera in (1, 2)
    ]
    groups, drivers = builder.make_new_parts(rows)
    assert {k: len(v) for k, v in drivers.items()} == {"train": 35, "val": 7, "test": 8}
    assert {"3mdad:S1", "3mdad:S2"} <= set(drivers["train"])
    assert {k: len(v) for k, v in groups.items()} == {"train": 70, "val": 14, "test": 16}
    assert builder.make_new_parts(rows) == (groups, drivers)


class TinyRetentionModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = torch.nn.Sequential(
            torch.nn.Linear(3 * 8 * 8, 16), torch.nn.BatchNorm1d(16), torch.nn.ReLU()
        )
        self.layer4 = torch.nn.Sequential(
            torch.nn.Linear(16, 8), torch.nn.BatchNorm1d(8), torch.nn.ReLU()
        )
        self.fc = torch.nn.Linear(8, 5)

    def forward(self, images):
        return self.fc(self.layer4(self.stem(images.flatten(1))))


def retention_settings():
    return {
        "trainable_prefixes": ["layer4.", "fc."],
        "freeze_batchnorm": True,
        "distillation_weight": 1.0,
        "temperature": 2.0,
    }


def test_retention_sampler_assigns_prescribed_source_mass():
    rows = parts()["train"]
    mass = {"state_farm": 0.6, "3mdad_RGB1": 0.2, "3mdad_RGB2": 0.2}
    weights = sample_weights(rows, mass)
    measured = {
        g: sum(w for r, w in zip(rows, weights, strict=True) if group_name(r) == g) for g in GROUPS
    }
    assert measured == pytest.approx(mass)
    with pytest.raises(ValueError, match="sum to one"):
        sample_weights(rows, dict.fromkeys(GROUPS, 0.6))


def test_frozen_features_bn_and_training_only_teacher_gradients():
    model = TinyRetentionModel()
    teacher = copy.deepcopy(model).eval().requires_grad_(False)
    config = {"retention": retention_settings()}
    policy = module.configure_retention(model, config)
    assert policy["trainable_parameters"] < policy["total_parameters"]
    original = copy.deepcopy(model.state_dict())
    module.set_update_mode(model, config)
    assert all(
        not block.training
        for block in model.modules()
        if isinstance(block, torch.nn.modules.batchnorm._BatchNorm)
    )
    images = torch.randn(4, 3, 8, 8)
    mask = torch.tensor([True, False, True, False])
    logits = torch.randn(4, 5, requires_grad=True)
    module.distillation_loss(logits, images, mask, teacher, 2).backward()
    assert logits.grad[~mask].abs().sum() == 0
    assert logits.grad[mask].abs().sum() > 0
    assert all(p.grad is None for p in teacher.parameters())
    optimizer = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=0.1)
    torch.nn.functional.cross_entropy(model(images), torch.tensor([0, 1, 2, 3])).backward()
    optimizer.step()
    for name, value in model.state_dict().items():
        if name.startswith("stem.") or "running_" in name or "num_batches" in name:
            assert torch.equal(value, original[name])
    assert not torch.equal(model.fc.weight, original["fc.weight"])


class TinyTransferModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.features = torch.nn.Sequential(
            torch.nn.Flatten(),
            torch.nn.Linear(3 * 8 * 8, 16),
            torch.nn.BatchNorm1d(16),
            torch.nn.ReLU(),
        )
        self.classifier = torch.nn.Sequential(torch.nn.Dropout(0.2), torch.nn.Linear(16, 5))

    def forward(self, images):
        return self.classifier(self.features(images))


def test_transfer_warmup_then_unfreeze_changes_only_expected_parameters():
    model = TinyTransferModel()
    config = {"transfer": {"warmup_epochs": 1}}
    original = copy.deepcopy(model.state_dict())
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    module.configure_transfer_epoch(model, config, 0)
    torch.nn.functional.cross_entropy(model(torch.randn(5, 3, 8, 8)), torch.arange(5)).backward()
    optimizer.step()
    assert all(
        torch.equal(v, original[k])
        for k, v in model.features.state_dict(prefix="features.").items()
    )
    assert not torch.equal(model.classifier[1].weight, original["classifier.1.weight"])
    module.configure_transfer_epoch(model, config, 1)
    optimizer.zero_grad(set_to_none=True)
    torch.nn.functional.cross_entropy(model(torch.randn(5, 3, 8, 8)), torch.arange(5)).backward()
    optimizer.step()
    assert not torch.equal(model.features[1].weight, original["features.1.weight"])
    assert model.features.training and all(p.requires_grad for p in model.parameters())


@pytest.mark.parametrize("recipe", ["v1", "retention", "transfer", "transfer_rejected"])
def test_epoch_checkpoint_resume_reproduces_uninterrupted_updates(tmp_path, monkeypatch, recipe):
    """Tiny generated images/model exercise resume; no real dataset is trained here."""
    rows = parts()
    roots = {k: tmp_path / k for k in ("state_farm", "3mdad")}
    for group in rows.values():
        for row in group:
            path = roots[row["dataset"]] / row["path"]
            path.parent.mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (8, 8), (30 * row["label_distraction"], 40, 70)).save(path)
    retention, transfer = recipe == "retention", recipe.startswith("transfer")
    score_calls = [0]
    if recipe == "transfer_rejected":
        real_score = module.score_groups

        def improving_but_ineligible(truth, predictions, rows):
            # Controlled validation fixture: learning improves, every guard still fails.
            report = real_score(truth, predictions, rows)
            score_calls[0] += 1
            for group in report:
                report[group]["macro_f1"] = min(score_calls[0] * 0.1, 0.4)
            return report

        monkeypatch.setattr(module, "score_groups", improving_but_ineligible)
    monkeypatch.setattr(
        module,
        "build_baseline",
        lambda *_: (
            TinyTransferModel()
            if transfer
            else TinyRetentionModel()
            if retention
            else torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(3 * 8 * 8, 5))
        ),
    )
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    parent = bundle / "initial_distraction.pt"
    torch.manual_seed(6)
    torch.save(module.build_baseline().state_dict(), parent)

    def digest(p):
        return hashlib.sha256(p.read_bytes()).hexdigest()

    config = {
        "class_ids": CLASS_IDS,
        "model": "resnet18",
        "label_key": "label_distraction",
        "evaluate_test": False,
        "initial_checkpoint_sha256": digest(parent),
        "seed": 42,
        "image_size": 8,
        "batch_size": 5,
        "num_workers": 0,
        "epochs": 2,
        "learning_rate": 0.001,
        "weight_decay": 0.001,
        "patience": 9,
        "max_validation_drop": dict.fromkeys(GROUPS, 0.03),
        "limitations": ["fixture"],
    }
    if transfer:
        config.update(
            model="efficientnet_b0",
            epochs=3,
            transfer={
                "initialization": "imagenet_backbone_random_five_class_head",
                "warmup_epochs": 1,
                "minimum_epochs": 2,
                "classifier_learning_rate": 0.002,
                "reference_validation_macro_f1": dict.fromkeys(GROUPS, 0.0),
            },
        )
    if retention:
        config.update(
            retention=retention_settings(),
            sampling_group_mass={"state_farm": 0.6, "3mdad_RGB1": 0.2, "3mdad_RGB2": 0.2},
        )
    if recipe == "transfer_rejected":
        config["patience"] = 1
        config["transfer"]["reference_validation_macro_f1"] = dict.fromkeys(GROUPS, 0.9)
    (bundle / "multiview_config.json").write_text(json.dumps(config))
    (bundle / "train_val.json").write_text(json.dumps(rows))
    marker = {"payload_sha256": {p.name: digest(p) for p in bundle.iterdir()}}
    (bundle / "MULTIVIEW_BUNDLE.json").write_text(json.dumps(marker))
    module.train(bundle, roots, tmp_path / "full", "cpu")
    original_save = module.save_atomic

    def interrupt_after_epoch(value, path):
        original_save(value, path)
        if Path(path).name == "last.pt" and value["next_epoch"] == 1:
            raise RuntimeError("simulated interruption")

    monkeypatch.setattr(module, "save_atomic", interrupt_after_epoch)
    score_calls[0] = 0
    with pytest.raises(RuntimeError, match="simulated interruption"):
        module.train(bundle, roots, tmp_path / "interrupted", "cpu")
    monkeypatch.setattr(module, "save_atomic", original_save)
    module.train(bundle, roots, tmp_path / "resumed", "cpu", tmp_path / "interrupted/last.pt")
    full = torch.load(tmp_path / "full/last.pt", weights_only=True)
    resumed = torch.load(tmp_path / "resumed/last.pt", weights_only=True)
    assert full["next_epoch"] == resumed["next_epoch"] == config["epochs"]
    assert all(torch.equal(v, resumed["model"][k]) for k, v in full["model"].items())
    assert full["best_epoch"] == resumed["best_epoch"]
    if transfer:
        assert all(
            torch.equal(v, resumed["candidate_model"][k])
            for k, v in full["candidate_model"].items()
        )
        assert (tmp_path / "full/candidate/best.pt").is_file()
        assert len(list((tmp_path / "full/epochs").glob("epoch_*.pt"))) == config["epochs"]
    if recipe == "transfer":
        module.train(bundle, roots, tmp_path / "budget", "cpu", stop_after_epoch=1)
        budget = torch.load(tmp_path / "budget/last.pt", weights_only=True)
        assert budget["next_epoch"] == 1
        module.train(bundle, roots, tmp_path / "budget_resumed", "cpu", tmp_path / "budget/last.pt")
        continued = torch.load(tmp_path / "budget_resumed/last.pt", weights_only=True)
        assert continued["next_epoch"] == 3
        assert all(torch.equal(v, continued["model"][k]) for k, v in full["model"].items())
    if recipe == "transfer_rejected":
        summary = json.loads((tmp_path / "full/summary.json").read_text())
        assert not (tmp_path / "full/best.pt").exists()
        assert summary["candidate_accepted"] is False
        assert summary["report_role"] == "unapproved_trained_candidate"
        assert summary["report_checkpoint"] == str(Path("candidate/best.pt"))
        assert summary["best_epoch"] == summary["best_candidate_epoch"] == 3
        assert summary["final_validation"] == dict.fromkeys(GROUPS, 0.4)
        assert summary["selected_initial_weights"] is False
        assert full["learning_stale"] == 0 and full["stale"] == 3
