import json
from unittest.mock import patch

import numpy as np
import pytest
import torch
import yaml
from test_eye_state_transfer import eye_fixture

from scripts import review_eye_finetuned_threshold as review
from scripts.analyze_eye_validation_thresholds import score_at
from src.data.manifest import load_manifest
from src.data.mrl import ImageDataset
from src.data.splits import saved_splits


def tiny_model(*_args):
    model = torch.nn.Sequential(
        torch.nn.AdaptiveAvgPool2d(1), torch.nn.Flatten(), torch.nn.Linear(3, 2)
    )
    with torch.no_grad():
        model[-1].weight.zero_()
        model[-1].bias.zero_()
        model[-1].weight[1, 0] = 4
    return model


def fixture(root):
    manifest = eye_fixture(root)
    parts = saved_splits(load_manifest(manifest), root / "splits.json")
    parent, run = root / "parent", root / "run"
    parent.mkdir()
    run.mkdir()
    for folder in (parent, run):
        (folder / "used_splits.json").write_text(json.dumps(parts))
    torch.save(tiny_model().state_dict(), parent / "best.pt")
    validation = parts["val"]
    truth = [r["label_drowsiness"] for r in validation]
    probabilities = [0.2 if y == 0 else 0.8 for y in truth]
    report = score_at(truth, probabilities, 0.5)
    (parent / "val.json").write_text(
        json.dumps(
            {
                "task": "eye-state",
                "dataset_scope": ["rt_bene"],
                "fast": False,
                "samples": len(truth),
                "macro_f1": report["macro_f1"],
                "confusion_matrix": [[report["tn"], report["fp"]], [report["fn"], report["tp"]]],
            }
        )
    )
    (parent / "val_predictions.csv").write_text(
        "label,prediction,p_0,p_1\n"
        + "".join(f"{y},{int(p > 0.5)},{1 - p},{p}\n" for y, p in zip(truth, probabilities))
    )
    config = {
        "task": "eye-state",
        "model": "efficientnet_b0",
        "label_key": "label_drowsiness",
        "class_ids": [0, 1],
        "evaluate_test": False,
        "seed": 42,
        "split_fractions": [0.7, 0.15, 0.15],
        "image_size": 64,
    }
    (run / "config.yaml").write_text(yaml.safe_dump(config))
    history = [{"epoch": i} for i in range(3)]
    (run / "history.json").write_text(json.dumps(history))
    (run / "summary.json").write_text(
        json.dumps(
            {
                "test_evaluated": False,
                "best_epoch": 0,
                "epochs_completed": 2,
                "decision_threshold": 0.87,
            }
        )
    )
    (root / "active.json").write_text('{"original_selection": true}')
    model = tiny_model()
    with torch.no_grad():
        model[-1].bias[1] = 1
    torch.save(
        {
            "next_epoch": 2,
            "history": history,
            "signature": {
                "config": config,
                "initial_checkpoint_sha256": review.sha256(parent / "best.pt"),
            },
            "model": model.state_dict(),
        },
        run / "last.pt",
    )
    paths = {
        "manifest": manifest,
        "splits": root / "splits.json",
        "run_config": run / "config.yaml",
        "run_summary": run / "summary.json",
        "run_history": run / "history.json",
        "run_splits": run / "used_splits.json",
        "parent_splits": parent / "used_splits.json",
        "parent_checkpoint": parent / "best.pt",
        "parent_predictions": parent / "val_predictions.csv",
        "parent_report": parent / "val.json",
        "candidate_checkpoint": run / "last.pt",
        "active_selection": root / "active.json",
    }
    recipe = {
        "task": "eye-state",
        "checkpoint_member": "model",
        "paths": {name: p.relative_to(root).as_posix() for name, p in paths.items()},
        "sha256": {name: review.sha256(p) for name, p in paths.items()},
        "validation_samples": len(validation),
        "validation_drivers": len({r["subject_id"] for r in validation}),
        "candidate_epoch": 2,
        "original_cutoff": 0.87,
    }
    recipe_file = root / "recipe.json"
    recipe_file.write_text(json.dumps(recipe))
    return recipe_file, paths, parts


def test_confidence_shift_can_change_decisions_without_improving_ranking():
    truth = np.array([0, 1, 0, 1])
    rows = [{"subject_id": f"s{i // 2}"} for i in range(4)]
    result = review.compare_scores(
        rows, truth, [0.2, 0.8, 0.3, 0.9], [0.95, 0.98, 0.96, 0.99], 0.87
    )
    updated = result["final_updated"]
    assert updated["at_original_cutoff"]["precision"] == 0.5
    assert updated["at_validation_fitted_cutoff"]["macro_f1"] == 1
    assert updated["average_precision"] == result["parent"]["average_precision"] == 1


def test_review_opens_only_validation_and_preserves_inputs_and_cached_results(
    tmp_path, monkeypatch
):
    recipe, paths, parts = fixture(tmp_path)
    snapshots = {name: p.read_bytes() for name, p in paths.items()}
    with patch("PIL.Image.open", side_effect=AssertionError("Inspection opened images")):
        plan = review.inspect_inputs(tmp_path, recipe)
    assert plan["validation"] == parts["val"]
    allowed = {r["path"] for r in parts["val"]}
    original = ImageDataset.__getitem__
    opened = []

    def guard(self, index):
        path = self.rows[index]["path"]
        assert path in allowed, "Non-validation image opened"
        opened.append(path)
        return original(self, index)

    monkeypatch.setattr(ImageDataset, "__getitem__", guard)
    monkeypatch.setattr(review, "build_baseline", tiny_model)
    output = tmp_path / "out"
    result = review.review(tmp_path, output, recipe, batch_size=2)
    assert set(opened) == allowed
    assert not result["test_accessed"] and not result["training_performed"]
    assert result["active_selection_changed"] is False
    assert snapshots == {name: p.read_bytes() for name, p in paths.items()}
    assert (output / "validation_review_reports.zip").is_file()
    with patch("PIL.Image.open", side_effect=AssertionError("Cached review repeated inference")):
        assert review.review(tmp_path, output, recipe) == result
    (output / "candidate_validation_predictions.csv").write_text("changed")
    with pytest.raises(ValueError, match="artifact changed"):
        review.review(tmp_path, output, recipe)


def test_changed_final_checkpoint_is_rejected_before_inference(tmp_path):
    recipe, paths, _ = fixture(tmp_path)
    paths["candidate_checkpoint"].write_bytes(b"different checkpoint")
    with pytest.raises(ValueError, match="Pinned input changed: candidate_checkpoint"):
        review.inspect_inputs(tmp_path, recipe)
