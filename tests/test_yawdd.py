import csv
import json
import zipfile
from collections import Counter

import pytest
import torch
from PIL import Image
from torch import nn

from src.data.manifest import load_manifest
from src.data.yawdd import mirror_subject, read_labels, square_face_box, subject_assignment
from src.train import phase1


def tiny_training_input(root):
    rows = []
    for subject in range(6):
        for label in range(2):
            name = f"s{subject}_{label}.png"
            Image.new("RGB", (64, 64), (label * 255, subject * 20, 0)).save(root / name)
            rows.append(
                {
                    "path": name,
                    "subject_id": f"mirror_male_{subject:03d}",
                    "dataset": "yawdd",
                    "label_distraction": -1,
                    "label_drowsiness": -1,
                    "label_yawning": label,
                }
            )
    manifest = root / "manifest.csv"
    with manifest.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return manifest


def tiny_model(*args):
    return nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(3, 2))


def test_provider_group_keeps_accessory_and_action_variants_together():
    assert mirror_subject("Mirror/3-MaleGlasses-Normal") == mirror_subject(
        "Mirror/3-MaleNoGlasses-Yawning"
    )
    assert mirror_subject("Mirror/3-FemaleNoGlasses-Yawning") != mirror_subject(
        "Mirror/3-MaleNoGlasses-Yawning"
    )
    with pytest.raises(ValueError, match="Mirror"):
        mirror_subject("Dash/3-MaleGlasses")
    assignment = subject_assignment([f"mirror_male_{i:03d}" for i in range(90)])
    assert Counter(assignment.values()) == {"train": 63, "val": 13, "test": 14}
    assert assignment == subject_assignment(reversed(sorted(assignment)))


def test_read_content_classes_and_mask_conflicting_duplicate_frames(tmp_path):
    path = tmp_path / "labels.zip"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("Mirror/3-MaleGlasses-Yawning/labels/00000000_0.txt", "1 .5 .5 .2 .2")
        archive.writestr("Mirror/3-MaleGlasses-Yawning/labels/00000001_0.txt", "0 .5 .5 .2 .2")
        archive.writestr("Mirror/3-MaleGlasses-Yawning/labels/00000001_1.txt", "1 .5 .5 .2 .2")
        archive.writestr("Dash/3-MaleGlasses/labels/00000000_0.txt", "0 .5 .5 .2 .2")
    assert read_labels(path) == {"Mirror/3-MaleGlasses-Yawning": {0: 1, 1: -1}}


def test_crop_box_is_bounded_and_unusable_landmarks_do_not_create_a_crop():
    x0, y0, x1, y1 = square_face_box([[0.8, 0.1], [1.1, 0.9]], 640, 480)
    assert 0 <= x0 < x1 <= 640 and 0 <= y0 < y1 <= 480
    assert square_face_box([[float("nan"), 0]], 640, 480) is None
    assert square_face_box([[0.5, 0.5], [0.501, 0.501]], 640, 480) is None


def test_binary_yawn_manifest_does_not_assign_alert_or_change_legacy_rows(tmp_path):
    path = tmp_path / "manifest.csv"
    path.write_text(
        "path,subject_id,dataset,label_distraction,label_drowsiness,label_yawning\n"
        "image.jpg,mirror_male_003,yawdd,-1,-1,0\n"
    )
    row = load_manifest(path)[0]
    assert row["label_yawning"] == 0
    assert row["label_drowsiness"] == row["label_distraction"] == -1
    path.write_text(
        "path,subject_id,dataset,label_distraction,label_drowsiness\n"
        "image.jpg,p002,state_farm,0,-1\n"
    )
    assert "label_yawning" not in load_manifest(path)[0]


def test_yawning_training_uses_its_own_target_and_keeps_test_unscored(tmp_path, monkeypatch):
    manifest = tiny_training_input(tmp_path)
    monkeypatch.setattr(phase1, "build_baseline", tiny_model)
    config = {
        "seed": 42,
        "model": "efficientnet_b0",
        "pretrained": False,
        "label_key": "label_yawning",
        "class_ids": [0, 1],
        "image_size": 64,
        "epochs": 1,
        "batch_size": 4,
        "num_workers": 0,
        "learning_rate": 0.001,
        "split_fractions": [0.7, 0.15, 0.15],
        "evaluate_test": False,
    }
    result = phase1.train(
        config, tmp_path, tmp_path / "model", tmp_path / "splits.json", manifest=manifest
    )
    assert not result["test_evaluated"]
    assert result["label_key"] == "label_yawning"
    assert json.loads((tmp_path / "model/val.json").read_text())["task"] == "yawning"


def test_interrupted_training_resumes_from_epoch_state_without_rescoring_test(
    tmp_path, monkeypatch
):
    manifest = tiny_training_input(tmp_path)
    monkeypatch.setattr(phase1, "build_baseline", tiny_model)
    config = {
        "seed": 42,
        "model": "efficientnet_b0",
        "pretrained": False,
        "label_key": "label_yawning",
        "class_ids": [0, 1],
        "image_size": 64,
        "epochs": 2,
        "batch_size": 4,
        "num_workers": 0,
        "learning_rate": 0.001,
        "split_fractions": [0.7, 0.15, 0.15],
        "evaluate_test": False,
        "save_training_state": True,
        "scheduler": "cosine",
    }
    predict = phase1.predict
    calls = 0

    def interrupt(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("simulated interruption")
        return predict(*args, **kwargs)

    monkeypatch.setattr(phase1, "predict", interrupt)
    with pytest.raises(RuntimeError, match="simulated interruption"):
        phase1.train(
            config, tmp_path, tmp_path / "interrupted", tmp_path / "splits.json", manifest=manifest
        )
    checkpoint = tmp_path / "interrupted/last.pt"
    assert torch.load(checkpoint, weights_only=True)["next_epoch"] == 1
    monkeypatch.setattr(phase1, "predict", predict)
    resumed = phase1.train(
        config,
        tmp_path,
        tmp_path / "resumed",
        tmp_path / "splits.json",
        manifest=manifest,
        resume=checkpoint,
    )
    phase1.train(
        config, tmp_path, tmp_path / "reference", tmp_path / "splits.json", manifest=manifest
    )
    assert json.loads((tmp_path / "resumed/history.json").read_text()) == json.loads(
        (tmp_path / "reference/history.json").read_text()
    )
    assert resumed["resumed_from"] == str(checkpoint)
    resumed_weights = torch.load(tmp_path / "resumed/best.pt", weights_only=True)
    reference_weights = torch.load(tmp_path / "reference/best.pt", weights_only=True)
    assert all(torch.equal(value, reference_weights[key]) for key, value in resumed_weights.items())
    assert not (tmp_path / "resumed/test.json").exists()
