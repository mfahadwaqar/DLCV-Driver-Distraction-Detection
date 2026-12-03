import ast
import csv
import json

import pytest
import torch
from PIL import Image

from scripts.build_eye_state_bundle import notebook
from src.data.manifest import load_manifest
from src.data.mrl import ImageDataset
from src.data.splits import saved_splits
from src.train import phase1


def eye_fixture(root):
    manifest = root / "manifest.csv"
    with manifest.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "path",
                "subject_id",
                "dataset",
                "label_distraction",
                "label_drowsiness",
            ]
        )
        for subject in range(3):
            for eye in (0, 1):
                name = f"s{subject}_{eye}.png"
                Image.new("RGB", (64, 64), (eye * 120, subject * 40, 20)).save(root / name)
                writer.writerow([name, f"s{subject:03d}", "rt_bene", -1, eye])
    return manifest


def test_eye_recipe_uses_pretrained_initialization_correct_labels_and_validation_only(
    tmp_path, monkeypatch
):
    manifest = eye_fixture(tmp_path)
    parts = saved_splits(load_manifest(manifest), tmp_path / "splits.json")
    forbidden = {r["path"] for r in parts["test"]}
    original = ImageDataset.__getitem__

    def guard(self, index):
        assert self.rows[index]["path"] not in forbidden, "Test images were opened in training"
        return original(self, index)

    def tiny_model(classes, pretrained, architecture):
        assert classes == 2 and pretrained is True and architecture == "efficientnet_b0"
        return torch.nn.Sequential(
            torch.nn.AdaptiveAvgPool2d(1), torch.nn.Flatten(), torch.nn.Linear(3, 2)
        )

    monkeypatch.setattr(ImageDataset, "__getitem__", guard)
    monkeypatch.setattr(phase1, "build_baseline", tiny_model)
    config = {
        "task": "eye-state",
        "label_key": "label_drowsiness",
        "seed": 42,
        "model": "efficientnet_b0",
        "pretrained": True,
        "class_ids": [0, 1],
        "image_size": 64,
        "epochs": 1,
        "batch_size": 4,
        "num_workers": 0,
        "learning_rate": 0.0001,
        "split_fractions": [0.7, 0.15, 0.15],
        "evaluate_test": False,
        "save_training_state": True,
    }
    summary = phase1.train(
        config, tmp_path, tmp_path / "model", tmp_path / "splits.json", manifest=manifest
    )
    assert not summary["test_evaluated"] and not summary["unsupported_classes"]
    report = json.loads((tmp_path / "model/val.json").read_text())
    assert report["class_order"] == ["Open eye", "Closed/blinking"]
    assert report["task"] == "eye-state"
    assert not (tmp_path / "model/test.json").exists()
    assert (tmp_path / "model/last.pt").is_file()


def test_eye_recipe_rejects_unrelated_dataset(tmp_path):
    manifest = eye_fixture(tmp_path)
    manifest.write_text(manifest.read_text().replace(",rt_bene,", ",state_farm,"))
    with pytest.raises(ValueError, match="RT-BENE"):
        phase1.train(
            {"task": "eye-state"},
            tmp_path,
            tmp_path / "model",
            tmp_path / "splits.json",
            manifest=manifest,
        )
    assert not (tmp_path / "model").exists()


def test_eye_notebook_controls_compile_and_reuse_existing_prepared_input():
    nb = notebook(
        {"source_tree_sha256": "source", "manifest_sha256": "manifest", "split_sha256": "splits"}
    )
    code = [c["source"] for c in nb["cells"] if c["cell_type"] == "code"]
    for index, source in enumerate(code):
        compile(source, f"eye-transfer-cell-{index}", "exec")
    assignments = {
        target.id: node.value
        for node in ast.parse(code[0]).body
        if isinstance(node, ast.Assign)
        for target in node.targets
        if isinstance(target, ast.Name)
    }
    assert assignments["RUN_TRAINING"].value is False
    assert assignments["FAST_RUN"].value is False
    assert "EYE_RUN_DIR" in code[3] and '"RUN_DIR"' not in code[3]
    assert "configs/rt_bene_pretrained.yaml" in code[3]
    assert '"--splits", str(SPLITS)' in code[3]
    assert "dlcv-prepared-training" in code[1]
    assert "fetch_rt_bene" not in "\n".join(code)
    assert "base64" not in "\n".join(code)
