import json

import pytest
import torch
from test_eye_state_transfer import eye_fixture

from src.data.manifest import load_manifest
from src.data.mrl import ImageDataset
from src.data.splits import fingerprint, saved_splits
from src.train import phase1
from src.train.hard_negatives import mine, sampling_weights, select_open_examples, sha256


def tiny_eye_model(*_args):
    model = torch.nn.Sequential(
        torch.nn.AdaptiveAvgPool2d(1), torch.nn.Flatten(), torch.nn.Linear(3, 2)
    )
    with torch.no_grad():
        model[-1].weight.zero_()
        model[-1].bias.zero_()
        model[-1].bias[1] = 4
        model[-1].weight[1, 0] = 4
    return model


def test_selection_covers_each_training_driver_and_never_selects_closed():
    rows = [
        {"path": f"{s}_{i}.png", "subject_id": s, "dataset": "rt_bene", "label_drowsiness": y}
        for s in ("rt_bene:s1", "rt_bene:s2")
        for i, y in enumerate((0, 0, 1))
    ]
    chosen, coverage = select_open_examples(rows, [0.1, 0.2, 0.99, 0.4, 0.8, 0.99], 0.05)
    assert chosen == ["rt_bene:s1_1.png", "rt_bene:s2_1.png"]
    assert len(coverage) == 2 and not any(p.endswith("_2.png") for p in chosen)


def test_mining_and_finetuning_never_open_test_or_mine_validation(tmp_path, monkeypatch):
    manifest = eye_fixture(tmp_path)
    rows = load_manifest(manifest)
    parts = saved_splits(rows, tmp_path / "splits.json")
    checkpoint = tmp_path / "parent.pt"
    torch.save(tiny_eye_model().state_dict(), checkpoint)
    config = {
        "task": "eye-state",
        "model": "efficientnet_b0",
        "label_key": "label_drowsiness",
        "seed": 42,
        "class_ids": [0, 1],
        "pretrained": False,
        "image_size": 64,
        "epochs": 3,
        "batch_size": 2,
        "num_workers": 0,
        "learning_rate": 1e-5,
        "split_fractions": [0.7, 0.15, 0.15],
        "evaluate_test": False,
        "save_training_state": True,
        "early_stopping_patience": 2,
        "initial_checkpoint_sha256": sha256(checkpoint),
        "mining_top_open_fraction": 0.05,
        "hard_negative_sampling_weight": 3,
        "decision_threshold": 0.8,
        "min_closed_precision": 0.8,
        "min_closed_recall": 0.85,
    }
    original = ImageDataset.__getitem__
    stage = "mining"
    opened = []
    allowed_mining = {r["path"] for r in parts["train"]}
    forbidden = {r["path"] for r in parts["test"]}

    def guard(self, index):
        path = self.rows[index]["path"]
        assert path not in forbidden
        if stage == "mining":
            assert path in allowed_mining
        opened.append(path)
        return original(self, index)

    monkeypatch.setattr(ImageDataset, "__getitem__", guard)
    monkeypatch.setattr("src.train.hard_negatives.build_baseline", tiny_eye_model)
    monkeypatch.setattr(phase1, "build_baseline", tiny_eye_model)
    before = sha256(checkpoint)
    result = mine(
        tmp_path, manifest, tmp_path / "splits.json", checkpoint, config, tmp_path / "mined", "cpu"
    )
    assert set(opened) == allowed_mining and result["prediction_count"] == len(parts["train"])
    stage = "finetune"
    opened.clear()
    summary = phase1.train(
        config,
        tmp_path,
        tmp_path / "model",
        tmp_path / "splits.json",
        manifest=manifest,
        init_checkpoint=checkpoint,
        hard_negatives=tmp_path / "mined/mining_manifest.json",
    )
    assert not summary["test_evaluated"] and summary["selected_initial_weights"]
    assert summary["best_epoch"] == 0 and summary["epochs_completed"] == 2
    assert sha256(checkpoint) == before
    parent = torch.load(checkpoint, weights_only=True)
    selected = torch.load(tmp_path / "model/best.pt", weights_only=True)
    assert all(torch.equal(value, selected[key]) for key, value in parent.items())
    assert not (tmp_path / "model/test.json").exists()
    assert json.loads((tmp_path / "model/val.json").read_text())["decision_threshold"] == 0.8

    # Resume restores the weighted sampler generator as well as the optimizer.
    original_predict = phase1.predict
    calls = 0

    def interrupt(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 3:
            raise RuntimeError("simulated fine-tuning interruption")
        return original_predict(*args, **kwargs)

    def run(output, resume=None):
        return phase1.train(
            config,
            tmp_path,
            output,
            tmp_path / "splits.json",
            manifest=manifest,
            init_checkpoint=checkpoint,
            hard_negatives=tmp_path / "mined/mining_manifest.json",
            resume=resume,
        )

    monkeypatch.setattr(phase1, "predict", interrupt)
    with pytest.raises(RuntimeError, match="simulated fine-tuning"):
        run(tmp_path / "interrupted")
    monkeypatch.setattr(phase1, "predict", original_predict)
    run(tmp_path / "resumed", tmp_path / "interrupted/last.pt")
    run(tmp_path / "reference")
    assert json.loads((tmp_path / "resumed/history.json").read_text()) == json.loads(
        (tmp_path / "reference/history.json").read_text()
    )
    resumed = torch.load(tmp_path / "resumed/last.pt", weights_only=True)["model"]
    reference = torch.load(tmp_path / "reference/last.pt", weights_only=True)["model"]
    assert all(torch.equal(value, reference[key]) for key, value in resumed.items())


def test_sampling_rejects_validation_paths_or_closed_examples(tmp_path):
    manifest = eye_fixture(tmp_path)
    rows = load_manifest(manifest)
    parts = saved_splits(rows, tmp_path / "splits.json")
    training = parts["train"]
    p = tmp_path / "mining.json"
    for invalid in (
        parts["val"][0]["path"],
        next(r["path"] for r in training if r["label_drowsiness"] == 1),
    ):
        p.write_text(
            json.dumps(
                {
                    "split": "train",
                    "dataset": "rt_bene",
                    "checkpoint_sha256": "parent",
                    "training_fingerprint": fingerprint(training),
                    "prediction_count": len(training),
                    "hard_negative_paths": [invalid],
                }
            )
        )
        with pytest.raises(ValueError, match="open-eye training"):
            sampling_weights(training, p, "parent")


def test_precision_and_recall_floors_are_both_enforced():
    config = {"min_closed_precision": 0.81, "min_closed_recall": 0.85}
    report = {"per_class": {"Closed/blinking": {"precision": 0.8, "recall": 0.99}}}
    assert not phase1.checkpoint_eligible(report, config)
    report["per_class"]["Closed/blinking"] = {"precision": 0.95, "recall": 0.8}
    assert not phase1.checkpoint_eligible(report, config)


def test_fine_notebook_is_readable_disabled_and_reuses_existing_data():
    import ast

    from scripts.build_eye_hard_negative_bundle import notebook

    nb = notebook(
        {"source_tree_sha256": "source", "manifest_sha256": "data", "split_sha256": "split"}
    )
    code = [c["source"] for c in nb["cells"] if c["cell_type"] == "code"]
    for index, source in enumerate(code):
        compile(source, f"fine-cell-{index}", "exec")
    controls = [
        n.value
        for n in ast.parse(code[0]).body
        if isinstance(n, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == "RUN_FINE_TUNING" for t in n.targets)
    ]
    assert len(controls) == 1 and controls[0].value is False
    assert "src.train.hard_negatives" in code[3]
    assert '"--init-checkpoint"' in code[3] and '"--hard-negatives"' in code[3]
    assert "dlcv-prepared-training" in code[1]
    assert "fetch_rt_bene" not in "\n".join(code)
