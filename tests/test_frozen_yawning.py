import ast
import csv
import json
from pathlib import Path

import pytest
import torch
import yaml
from PIL import Image

from src.data.manifest import load_manifest
from src.data.splits import saved_splits
from src.eval.frozen_distraction import evaluate, inspect_inputs, sha256
from src.models.baseline import build_baseline


@pytest.fixture
def yawning_fixture(tmp_path):
    # Synthetic images/random weights check software only, not yawning performance.
    torch.set_num_threads(2)
    images = tmp_path / "data/prepared"
    images.mkdir(parents=True)
    manifest = images / "manifest.csv"
    with manifest.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "path",
                "subject_id",
                "dataset",
                "label_distraction",
                "label_drowsiness",
                "label_yawning",
            ]
        )
        for subject in range(3):
            for label in (0, 1):
                name = f"s{subject}_{label}.png"
                Image.new("RGB", (64, 64), (label * 130, subject * 20, 40)).save(images / name)
                writer.writerow([name, f"provider_{subject}", "yawdd", -1, -1, label])
    split_path = images / "splits.json"
    parts = saved_splits(load_manifest(manifest), split_path)
    folder = tmp_path / "results/fixture/model"
    folder.mkdir(parents=True)
    torch.save(build_baseline(2, False, "efficientnet_b0").state_dict(), folder / "best.pt")
    config = {
        "model": "efficientnet_b0",
        "image_size": 64,
        "class_ids": [0, 1],
        "label_key": "label_yawning",
        "evaluate_test": False,
    }
    summary = {
        "training_performed": True,
        "fast": False,
        "test_evaluated": False,
        "model": "efficientnet_b0",
        "best_epoch": 1,
        "macro_f1": {"val": 0.5},
    }
    for name, value in {
        "summary.json": summary,
        "history.json": [{"epoch": 1, "val_macro_f1": 0.5}],
        "used_splits.json": parts,
        "val.json": {"per_class": {"accuracy": 0.5}},
    }.items():
        (folder / name).write_text(json.dumps(value))
    (folder / "config.yaml").write_text(yaml.safe_dump(config))
    selection = {
        "task": "yawning",
        "experiment": "fixture",
        "model_dir": "results/fixture/model",
        **{key: config[key] for key in ("model", "image_size", "class_ids")},
        "checkpoint_sha256": sha256(folder / "best.pt"),
        "manifest": "data/prepared/manifest.csv",
        "manifest_sha256": sha256(manifest),
        "splits": "data/prepared/splits.json",
        "split_sha256": sha256(split_path),
        "split_fingerprint": json.loads(split_path.read_text())["fingerprint"],
        "test_samples": 2,
        "test_subjects": 1,
        "best_epoch": 1,
        "selection_metric": "validation_macro_f1",
        "validation_macro_f1": 0.5,
        "validation_accuracy": 0.5,
    }
    declaration = tmp_path / "selection.json"
    declaration.write_text(json.dumps(selection))
    return tmp_path, declaration, parts


def test_yawning_inspection_never_opens_test_images(yawning_fixture, monkeypatch):
    root, selection, _ = yawning_fixture
    monkeypatch.setattr(Image, "open", lambda *_a, **_k: pytest.fail("Inspection opened image"))
    plan = inspect_inputs(root, selection)
    assert plan["ready"] and plan["test_samples"] == 2
    assert not plan["inference_performed"]


def test_yawning_inference_only_test_rows_no_training_or_weight_change(
    yawning_fixture, monkeypatch
):
    root, selection, parts = yawning_fixture
    allowed = {(root / "data/prepared" / r["path"]).resolve() for r in parts["test"]}
    opened = []
    original_open, original_train = Image.open, torch.nn.Module.train

    def open_test_only(path, *args, **kwargs):
        assert Path(path).resolve() in allowed, "Non-test image was opened"
        opened.append(Path(path).resolve())
        return original_open(path, *args, **kwargs)

    def inference_only(self, mode=True):
        assert mode is False, "Model entered training mode"
        return original_train(self, mode)

    monkeypatch.setattr(Image, "open", open_test_only)
    monkeypatch.setattr(torch.nn.Module, "train", inference_only)
    monkeypatch.setattr(torch.optim, "AdamW", lambda *_a, **_k: pytest.fail("Optimizer created"))
    monkeypatch.setattr(torch.optim, "Adam", lambda *_a, **_k: pytest.fail("Optimizer created"))
    checkpoint = root / "results/fixture/model/best.pt"
    before = sha256(checkpoint)
    output = root / "output"
    result = evaluate(root, output, batch_size=2, selection_path=selection)
    assert set(opened) == allowed and len(opened) == 2
    assert sha256(checkpoint) == before
    assert result["task"] == "yawning" and not result["training_performed"]
    assert result["test_evaluated"] and result["validation_macro_f1"] == 0.5
    assert all(r["yawn_support"] == 1 for r in result["per_driver"].values())
    report = json.loads((output / "test.json").read_text())
    assert report["class_order"] == ["No yawn", "Yawn"]
    assert report["samples"] == sum(map(sum, report["confusion_matrix"])) == 2
    with pytest.raises(ValueError, match="preserve"):
        evaluate(root, output, selection_path=selection)


@pytest.mark.parametrize("change", ["task", "validation_accuracy", "class_ids"])
def test_yawning_freeze_rejects_changed_task_or_selection(yawning_fixture, change):
    root, selection, _ = yawning_fixture
    data = json.loads(selection.read_text())
    data[change] = {"task": "distraction", "validation_accuracy": 0.9, "class_ids": [1, 0]}[change]
    selection.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        inspect_inputs(root, selection)


def test_yawning_notebook_default_is_inspection_only_and_cells_compile():
    notebook = json.loads(Path("notebooks/yawdd_yawning_testing.ipynb").read_text())
    code = ["".join(c["source"]) for c in notebook["cells"] if c["cell_type"] == "code"]
    for index, source in enumerate(code):
        compile(source, f"yawning-test-cell-{index}", "exec")
    controls = [
        node.value
        for node in ast.parse(code[0]).body
        if isinstance(node, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == "RUN_TESTING" for t in node.targets)
    ]
    # The user legitimately enables and saves a completed notebook.
    assert len(controls) == 1 and isinstance(controls[0], ast.Constant)
    assert type(controls[0].value) is bool
    assert "RUN_TRAINING" not in "\n".join(code)
    assert "base64" not in "\n".join(code)
