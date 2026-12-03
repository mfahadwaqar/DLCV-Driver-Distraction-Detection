import json
from unittest.mock import patch

import numpy as np
import pytest
import torch
from test_eye_state_transfer import eye_fixture

from src.data.manifest import load_manifest
from src.data.mrl import ImageDataset
from src.data.splits import saved_splits
from src.train import eye_classifier as experiment


class TinyFrozenModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.features = torch.nn.Sequential(
            torch.nn.Conv2d(3, 3, 1), torch.nn.BatchNorm2d(3), torch.nn.ReLU()
        )
        self.avgpool = torch.nn.AdaptiveAvgPool2d(1)
        self.classifier = torch.nn.Sequential(torch.nn.Dropout(0.2), torch.nn.Linear(3, 2))
        with torch.no_grad():
            self.features[0].weight.zero_()
            for i in range(3):
                self.features[0].weight[i, i, 0, 0] = 1
            self.features[0].bias.fill_(3)
            self.classifier[1].weight.zero_()
            self.classifier[1].bias.zero_()
            self.classifier[1].weight[1, 0] = 4
            self.classifier[1].bias[1] = -7

    def forward(self, x):
        return self.classifier(self.avgpool(self.features(x)).flatten(1))


def fixture(root, monkeypatch):
    manifest = eye_fixture(root)
    splits = root / "splits.json"
    parts = saved_splits(load_manifest(manifest), splits)
    checkpoint = root / "parent.pt"
    torch.save(TinyFrozenModel().state_dict(), checkpoint)
    monkeypatch.setattr(experiment, "build_baseline", lambda *_: TinyFrozenModel())
    config = {
        "seed": 42,
        "task": "eye-state",
        "class_ids": [0, 1],
        "model": "efficientnet_b0",
        "initial_checkpoint_sha256": experiment.sha256(checkpoint),
        "split_fractions": [0.7, 0.15, 0.15],
        "feature_dim": 3,
        "image_size": 64,
        "num_workers": 0,
        "batch_size": 1,
        "cache_commit_batches": 1,
        "variants": ["equal", "existing"],
        "original_cutoff": 0.5,
        "expected_parent_macro_f1": 1.0,
        "head_batch_size": 2,
        "learning_rate": 0.001,
        "weight_decay": 0.0001,
        "epochs": 2,
        "early_stopping_patience": 2,
        "min_closed_precision": 0.8,
        "min_closed_recall": 0.85,
    }
    return manifest, splits, checkpoint, config, parts


def test_partial_feature_cache_resumes_without_test_images_and_keeps_backbone_frozen(
    tmp_path, monkeypatch
):
    manifest, splits, checkpoint, config, parts = fixture(tmp_path, monkeypatch)
    cache = tmp_path / "cache"
    original = ImageDataset.__getitem__
    allowed = {r["path"] for s in ("train", "val") for r in parts[s]}
    opened = []
    interrupt = True

    def guard(self, index):
        path = self.rows[index]["path"]
        assert path in allowed, "A test image was opened"
        if interrupt and len(opened) == 1:
            raise RuntimeError("simulate cache interruption")
        opened.append(path)
        return original(self, index)

    monkeypatch.setattr(ImageDataset, "__getitem__", guard)
    with pytest.raises(RuntimeError, match="cache interruption"):
        experiment.cache_features(tmp_path, manifest, splits, checkpoint, config, cache, "cpu")
    progress = json.loads((cache / "progress.json").read_text())
    assert progress["chunks"]["train"][0]["stop"] == 1
    first = opened[0]
    interrupt = False
    metadata = experiment.cache_features(
        tmp_path, manifest, splits, checkpoint, config, cache, "cpu"
    )
    assert set(opened) == allowed and opened.count(first) == 1
    before = experiment.sha256(checkpoint)
    with patch("PIL.Image.open", side_effect=AssertionError("Head training opened images")):
        summary = experiment.train_heads(
            tmp_path, manifest, splits, checkpoint, config, cache, tmp_path / "fit", "cpu"
        )
    assert summary["selection"]["variant"] == "parent" and summary["selection"]["epoch"] == 0
    assert summary["batchnorm_frozen"] and not summary["test_evaluated"]
    selected = torch.load(tmp_path / "fit/best.pt", weights_only=True)
    parent = torch.load(checkpoint, weights_only=True)
    assert all(torch.equal(v, selected[k]) for k, v in parent.items())
    assert before == experiment.sha256(checkpoint)
    assert metadata["samples"] == {"train": 2, "val": 2}
    for variant in ("equal", "existing"):
        state = torch.load(tmp_path / f"fit/{variant}/last.pt", weights_only=True)
        assert state["next_epoch"] == 2 and set(state["head"]) == {"1.weight", "1.bias"}


def test_classifier_resume_restores_dropout_and_batch_order(tmp_path, monkeypatch):
    manifest, splits, checkpoint, config, _ = fixture(tmp_path, monkeypatch)
    cache = tmp_path / "cache"
    experiment.cache_features(tmp_path, manifest, splits, checkpoint, config, cache, "cpu")
    original = experiment.eligible_point
    calls = 0

    def interrupted(*args):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("simulate head interruption")
        return original(*args)

    monkeypatch.setattr(experiment, "eligible_point", interrupted)
    with pytest.raises(RuntimeError, match="head interruption"):
        experiment.train_heads(
            tmp_path, manifest, splits, checkpoint, config, cache, tmp_path / "fit", "cpu"
        )
    monkeypatch.setattr(experiment, "eligible_point", original)
    with patch("PIL.Image.open", side_effect=AssertionError("Head resume opened images")):
        experiment.train_heads(
            tmp_path, manifest, splits, checkpoint, config, cache, tmp_path / "fit", "cpu"
        )
        experiment.train_heads(
            tmp_path, manifest, splits, checkpoint, config, cache, tmp_path / "reference", "cpu"
        )
    for variant in ("equal", "existing"):
        resumed = torch.load(tmp_path / f"fit/{variant}/last.pt", weights_only=True)
        reference = torch.load(tmp_path / f"reference/{variant}/last.pt", weights_only=True)
        assert resumed["history"] == reference["history"]
        assert all(torch.equal(v, reference["head"][k]) for k, v in resumed["head"].items())


def test_corrupt_committed_features_are_rejected(tmp_path, monkeypatch):
    manifest, splits, checkpoint, config, _ = fixture(tmp_path, monkeypatch)
    cache = tmp_path / "cache"
    experiment.cache_features(tmp_path, manifest, splits, checkpoint, config, cache, "cpu")
    features = np.lib.format.open_memmap(cache / "train_features.npy", mode="r+")
    features[0, 0] += 1
    features.flush()
    with pytest.raises(ValueError, match="chunk is damaged"):
        experiment.cache_features(tmp_path, manifest, splits, checkpoint, config, cache, "cpu")


def test_improved_head_exports_a_loadable_model_with_identical_backbone(tmp_path, monkeypatch):
    manifest, splits, checkpoint, config, _ = fixture(tmp_path, monkeypatch)
    parent = TinyFrozenModel()
    with torch.no_grad():
        parent.classifier[1].weight.zero_()
        parent.classifier[1].bias.zero_()
        parent.classifier[1].bias[1] = 0.1
    torch.save(parent.state_dict(), checkpoint)
    config.update(
        initial_checkpoint_sha256=experiment.sha256(checkpoint),
        expected_parent_macro_f1=1 / 3,
        min_closed_precision=0.4,
    )
    cache = tmp_path / "cache"
    experiment.cache_features(tmp_path, manifest, splits, checkpoint, config, cache, "cpu")
    with patch("PIL.Image.open", side_effect=AssertionError("Head fitting opened images")):
        summary = experiment.train_heads(
            tmp_path, manifest, splits, checkpoint, config, cache, tmp_path / "fit", "cpu"
        )
    assert summary["selection"]["variant"] == "equal"
    assert summary["selection"]["epoch"] > 0 and summary["selection"]["metrics"]["macro_f1"] == 1
    loaded = TinyFrozenModel()
    loaded.load_state_dict(torch.load(tmp_path / "fit/best.pt", weights_only=True), strict=True)
    assert experiment.backbone_digest(loaded) == experiment.backbone_digest(parent)
    assert not torch.equal(loaded.classifier[1].weight, parent.classifier[1].weight)


def test_classifier_notebook_is_readable_disabled_and_uses_existing_data():
    import ast

    from scripts.build_eye_classifier_bundle import notebook

    nb = notebook(
        {"source_tree_sha256": "source", "manifest_sha256": "data", "split_sha256": "split"}
    )
    code = [c["source"] for c in nb["cells"] if c["cell_type"] == "code"]
    for i, source in enumerate(code):
        compile(source, f"classifier-cell-{i}", "exec")
    controls = {
        target.id: node.value
        for node in ast.parse(code[0]).body
        if isinstance(node, ast.Assign)
        for target in node.targets
        if isinstance(target, ast.Name)
    }
    assert controls["RUN_CLASSIFIER_TRAINING"].value is False
    assert "dlcv-prepared-training" in code[1]
    assert "src.train.eye_classifier" in code[3]
    assert "package_feature_cache" in code[3]
    assert "base64" not in "\n".join(code) and "fetch_rt_bene" not in "\n".join(code)
