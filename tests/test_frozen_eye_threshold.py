import ast
import csv
import hashlib
import json
import math
from pathlib import Path

import pytest
import torch
import yaml
from PIL import Image

from src.data.manifest import load_manifest
from src.data.schema import EYE_STATE
from src.data.splits import saved_splits
from src.eval.frozen_distraction import evaluate, inspect_inputs, sha256
from src.eval.metrics import classification_metrics
from src.models.baseline import build_baseline


@pytest.fixture
def eye_threshold_fixture(tmp_path):
    # Synthetic images and constant random-model outputs exercise software, not accuracy.
    torch.set_num_threads(2)
    images = tmp_path / "data/prepared"
    images.mkdir(parents=True)
    manifest = images / "manifest.csv"
    with manifest.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["path", "subject_id", "dataset", "label_distraction", "label_drowsiness"])
        for subject in range(3):
            for target in (0, 1):
                name = f"s{subject}_{target}.png"
                Image.new("RGB", (64, 64), (subject * 40, target * 120, 50)).save(images / name)
                writer.writerow([name, f"s{subject}", "rt_bene", -1, target])
    split_path = images / "splits.json"
    parts = saved_splits(load_manifest(manifest), split_path)
    folder = tmp_path / "results/fixture/model"
    folder.mkdir(parents=True)
    model = build_baseline(2, False, "efficientnet_b0")
    with torch.no_grad():
        model.classifier[-1].weight.zero_()
        model.classifier[-1].bias.copy_(torch.tensor([math.log(0.3), math.log(0.7)]))
    torch.save(model.state_dict(), folder / "best.pt")
    raw = classification_metrics([0, 1], [1, 1], EYE_STATE)
    config = {
        "task": "eye-state",
        "label_key": "label_drowsiness",
        "model": "efficientnet_b0",
        "class_ids": [0, 1],
        "image_size": 64,
        "evaluate_test": False,
    }
    (folder / "config.yaml").write_text(yaml.safe_dump(config))
    for name, value in {
        "summary.json": {
            "training_performed": True,
            "fast": False,
            "test_evaluated": False,
            "model": "efficientnet_b0",
            "best_epoch": 1,
            "macro_f1": {"val": raw["macro_f1"]},
        },
        "history.json": [{"epoch": 1, "val_macro_f1": raw["macro_f1"]}],
        "val.json": raw,
        "used_splits.json": parts,
    }.items():
        (folder / name).write_text(json.dumps(value))
    predictions = folder / "val_predictions.csv"
    with predictions.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["label", "prediction", "p_0", "p_1"])
        writer.writerows([[0, 1, 0.3, 0.7], [1, 1, 0.1, 0.9]])
    membership = [(r["subject_id"], r["path"], r["label_drowsiness"]) for r in parts["val"]]
    proposal = {
        "checkpoint_sha256": sha256(folder / "best.pt"),
        "threshold": 0.8,
        "task": "eye-state",
        "class_ids": [0, 1],
        "test_accessed": False,
        "decision": "closed if p_1 > threshold, otherwise open",
        "selection_objective": "maximum validation macro-F1; ties fixed in advance",
        "validation_predictions_sha256": sha256(predictions),
        "validation_membership_sha256": hashlib.sha256(
            json.dumps(membership, sort_keys=True).encode()
        ).hexdigest(),
    }
    proposal_path = tmp_path / "proposal.json"
    proposal_path.write_text(json.dumps(proposal))
    selection = {
        "task": "eye-state",
        "experiment": "fixture",
        "model_dir": "results/fixture/model",
        "model": "efficientnet_b0",
        "class_ids": [0, 1],
        "image_size": 64,
        "checkpoint_sha256": sha256(folder / "best.pt"),
        "manifest": "data/prepared/manifest.csv",
        "manifest_sha256": sha256(manifest),
        "splits": "data/prepared/splits.json",
        "split_sha256": sha256(split_path),
        "split_fingerprint": json.loads(split_path.read_text())["fingerprint"],
        "test_samples": 2,
        "test_subjects": 1,
        "selection_metric": "validation_macro_f1",
        "validation_macro_f1": raw["macro_f1"],
        "validation_accuracy": 0.5,
        "best_epoch": 1,
        "decision_threshold": 0.8,
        "threshold_proposal": "proposal.json",
        "threshold_proposal_sha256": sha256(proposal_path),
        "operating_point_validation": {
            "threshold": 0.8,
            "accuracy": 1,
            "macro_f1": 1,
            "precision": 1,
            "recall": 1,
            "closed_f1": 1,
            "tn": 1,
            "fp": 0,
            "fn": 0,
            "tp": 1,
        },
    }
    path = tmp_path / "selection.json"
    path.write_text(json.dumps(selection))
    return tmp_path, path, parts


def test_eye_inspection_does_not_open_images(eye_threshold_fixture, monkeypatch):
    root, selection, _ = eye_threshold_fixture
    monkeypatch.setattr(Image, "open", lambda *_a, **_k: pytest.fail("Inspection decoded image"))
    plan = inspect_inputs(root, selection)
    assert plan["ready"] and not plan["inference_performed"]


def test_eye_test_uses_fixed_cutoff_only_test_images_and_preserves_weights(
    eye_threshold_fixture, monkeypatch
):
    root, selection, parts = eye_threshold_fixture
    allowed = {(root / "data/prepared" / r["path"]).resolve() for r in parts["test"]}
    opened = []
    original_open, original_train = Image.open, torch.nn.Module.train

    def test_only(path, *args, **kwargs):
        assert Path(path).resolve() in allowed, "Non-test image opened"
        opened.append(Path(path).resolve())
        return original_open(path, *args, **kwargs)

    def inference_only(self, mode=True):
        assert mode is False, "Training mode entered"
        return original_train(self, mode)

    monkeypatch.setattr(Image, "open", test_only)
    monkeypatch.setattr(torch.nn.Module, "train", inference_only)
    monkeypatch.setattr(torch.optim, "Adam", lambda *_a, **_k: pytest.fail("Optimizer created"))
    monkeypatch.setattr(torch.optim, "AdamW", lambda *_a, **_k: pytest.fail("Optimizer created"))
    checkpoint = root / "results/fixture/model/best.pt"
    before = sha256(checkpoint)
    output = root / "output"
    summary = evaluate(root, output, batch_size=2, selection_path=selection)
    assert set(opened) == allowed and len(opened) == 2 and sha256(checkpoint) == before
    with (output / "test_predictions.csv").open(newline="") as stream:
        predictions = list(csv.DictReader(stream))
    # p_closed=.7 would be closed under argmax, but the frozen .8 cutoff returns open.
    assert [int(r["prediction"]) for r in predictions] == [0, 0]
    assert all(float(r["p_1"]) > 0.5 for r in predictions)
    assert summary["decision_threshold"] == 0.8 and summary["validation_macro_f1"] == 1
    assert summary["checkpoint_selection_validation_macro_f1"] < 1
    assert not summary["training_performed"] and summary["test_evaluated"]
    assert (output / "threshold_proposal.json").is_file()
    assert all(r["closed_support"] == 1 for r in summary["per_driver"].values())
    with pytest.raises(ValueError, match="preserve"):
        evaluate(root, output, selection_path=selection)


@pytest.mark.parametrize("change", ["cutoff", "proposal", "probabilities", "validation_score"])
def test_eye_freeze_rejects_drift_before_test(eye_threshold_fixture, change):
    root, path, _ = eye_threshold_fixture
    selection = json.loads(path.read_text())
    if change == "cutoff":
        selection["decision_threshold"] = 0.5
    elif change == "proposal":
        proposal = json.loads((root / "proposal.json").read_text())
        proposal["threshold"] = 0.6
        (root / "proposal.json").write_text(json.dumps(proposal))
    elif change == "probabilities":
        (root / "results/fixture/model/val_predictions.csv").write_text("changed")
    else:
        selection["operating_point_validation"]["macro_f1"] = 0.9
    path.write_text(json.dumps(selection))
    with pytest.raises(ValueError):
        inspect_inputs(root, path)


def test_eye_testing_notebook_has_explicit_boolean_control_and_readable_code():
    nb = json.loads(Path("notebooks/eye_state_threshold_testing.ipynb").read_text())
    code = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    for index, source in enumerate(code):
        compile(source, f"eye-threshold-test-cell-{index}", "exec")
    controls = [
        n.value
        for n in ast.parse(code[0]).body
        if isinstance(n, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == "RUN_TESTING" for t in n.targets)
    ]
    assert len(controls) == 1 and type(controls[0].value) is bool
    assert "RUN_TRAINING" not in "\n".join(code)
    assert "base64" not in "\n".join(code)
