import csv
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from scripts.analyze_eye_validation_thresholds import score_at
from src.data.splits import fingerprint
from src.train import eye_svm as experiment


def fixture(root):
    cache = root / "cache"
    cache.mkdir()
    parts = {}
    for split, drivers in (("train", range(4)), ("val", [9])):
        rows, vectors = [], []
        for driver in drivers:
            for j in range(8):
                y = j % 2
                rows.append(
                    {
                        "path": f"s{driver}/{j}.png",
                        "subject_id": f"rt_bene:s{driver}",
                        "dataset": "rt_bene",
                        "label_drowsiness": y,
                    }
                )
                vectors.append([2 * y - 1 + 0.01 * driver, 0.1 * driver])
        np.save(cache / f"{split}_features.npy", np.array(vectors, dtype=np.float32))
        parts[split] = rows
    manifest = {
        "signature": {
            "membership": {s: fingerprint(r) for s, r in parts.items()},
            "checkpoint_sha256": "original-cnn",
        },
        "feature_files_sha256": {s: experiment.digest(cache / f"{s}_features.npy") for s in parts},
    }
    (cache / "cache_manifest.json").write_text(json.dumps(manifest))
    parent = root / "parent.csv"
    with parent.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["label", "p_1"])
        writer.writerows(
            (r["label_drowsiness"], 0.8 if r["label_drowsiness"] else 0.2) for r in parts["val"]
        )
    metadata = root / "metadata.json"
    metadata.write_text(
        json.dumps(
            {
                "parts": parts,
                "cache_manifest_sha256": experiment.digest(cache / "cache_manifest.json"),
                "parent_predictions_sha256": experiment.digest(parent),
                "feature_dim": 2,
                "original_checkpoint_sha256": "original-cnn",
            }
        )
    )
    config = {
        "seed": 42,
        "development_driver_count": 1,
        "C_values": [0.001, 0.01, 0.1],
        "class_weight": "balanced",
        "max_iter": 10000,
        "tol": 0.0001,
        "min_closed_precision": 0.8,
        "min_closed_recall": 0.85,
        "original_cutoff": 0.5,
        "expected_parent_macro_f1": 1.0,
    }
    return metadata, cache, parent, config, parts


def test_margin_curve_handles_negative_scores_ties_and_extreme_decisions():
    truth = [0, 1, 0, 1, 1, 0]
    margins = [-5, -1, 0, 0, 4, 9]
    curve = experiment.margin_curve(truth, margins)
    assert any(p["tp"] == 3 and p["fp"] == 3 for p in curve)
    assert any(p["tp"] == p["fp"] == 0 for p in curve)
    for point in curve:
        expected = score_at(truth, margins, point["threshold"])
        for key, value in point.items():
            assert value == pytest.approx(expected[key])


def test_scaler_and_regularization_use_training_groups_before_validation(tmp_path, monkeypatch):
    metadata, cache, parent, config, parts = fixture(tmp_path)
    output = tmp_path / "out"
    fit_ids, dev_ids, _ = experiment.head_development(parts["train"], 1, 42)
    train = np.load(cache / "train_features.npy")
    observed = []
    original_fit = experiment.StandardScaler.fit

    def scaler_guard(self, values, *args, **kwargs):
        observed.append(np.array(values))
        return original_fit(self, values, *args, **kwargs)

    original_load = experiment.np.load

    def load_guard(path, *args, **kwargs):
        if Path(path).name == "val_features.npy":
            assert (output / "chosen_regularization.json").is_file()
            assert (output / "model_info.json").is_file()
        return original_load(path, *args, **kwargs)

    monkeypatch.setattr(experiment.StandardScaler, "fit", scaler_guard)
    monkeypatch.setattr(experiment.np, "load", load_guard)
    snapshots = {p: p.read_bytes() for p in (metadata, parent, *cache.iterdir())}
    with patch("PIL.Image.open", side_effect=AssertionError("SVM opened images")):
        result = experiment.run(metadata, cache, parent, config, output)
    assert len(observed) == 2
    assert np.array_equal(observed[0], train[fit_ids])
    assert np.array_equal(observed[1], train)
    assert not set(fit_ids) & set(dev_ids)
    assert result["chosen_C"] == 0.001  # all perfect development AP; tie prefers lower C.
    assert result["validation_selection"] == "parent" and not result["active_model_changed"]
    assert not result["test_accessed"] and not result["image_extraction_performed"]
    assert all(p.read_bytes() == data for p, data in snapshots.items())
    with patch.object(experiment, "fit_model", side_effect=AssertionError("Repeated fit")):
        assert experiment.run(metadata, cache, parent, config, output) == result


def test_completed_C_trials_are_reused_after_interruption(tmp_path, monkeypatch):
    metadata, cache, parent, config, _ = fixture(tmp_path)
    original = experiment.fit_model
    calls = 0

    def interrupt(*args):
        nonlocal calls
        calls += 1
        if calls == 3:
            raise RuntimeError("simulate solver interruption")
        return original(*args)

    monkeypatch.setattr(experiment, "fit_model", interrupt)
    with pytest.raises(RuntimeError, match="solver interruption"):
        experiment.run(metadata, cache, parent, config, tmp_path / "out")
    resumed_calls = []

    def resumed(*args):
        resumed_calls.append(args[-1])
        return original(*args)

    monkeypatch.setattr(experiment, "fit_model", resumed)
    result = experiment.run(metadata, cache, parent, config, tmp_path / "out")
    assert resumed_calls == [0.1, 0.001]  # remaining trial, then final model.
    assert result["validation_selection"] == "parent"


def test_cache_or_identity_changes_are_rejected(tmp_path):
    metadata, cache, parent, _, _ = fixture(tmp_path)
    features = np.lib.format.open_memmap(cache / "train_features.npy", mode="r+")
    features[0, 0] += 1
    features.flush()
    with pytest.raises(ValueError, match="feature SHA-256"):
        experiment.inspect_inputs(metadata, cache, parent)


def test_improving_svm_has_portable_parameters_and_no_automatic_model_change(tmp_path):
    metadata, cache, parent, config, parts = fixture(tmp_path)
    with parent.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["label", "p_1"])
        writer.writerows((r["label_drowsiness"], 0.2) for r in parts["val"])
    data = json.loads(metadata.read_text())
    data["parent_predictions_sha256"] = experiment.digest(parent)
    metadata.write_text(json.dumps(data))
    config["expected_parent_macro_f1"] = 1 / 3
    output = tmp_path / "out"
    result = experiment.run(metadata, cache, parent, config, output)
    assert result["validation_selection"] == "svm" and not result["active_model_changed"]
    assert result["best_eligible_svm_point"]["macro_f1"] == 1
    scores = experiment.parameter_margins(
        output / "svm_parameters.npz", np.load(cache / "val_features.npy")
    )
    with (output / "validation_predictions.csv").open(newline="") as stream:
        saved = list(csv.DictReader(stream))
    assert np.allclose(scores, [float(r["margin"]) for r in saved], rtol=0, atol=1e-12)


def test_notebook_compiles_disabled_and_needs_no_image_input():
    import ast

    from scripts.build_eye_svm_bundle import notebook

    nb = notebook(
        {"source_tree_sha256": "source", "manifest_sha256": "manifest", "split_sha256": "split"}
    )
    code = [c["source"] for c in nb["cells"] if c["cell_type"] == "code"]
    for i, source in enumerate(code):
        compile(source, f"svm-cell-{i}", "exec")
    assignments = {
        t.id: node.value
        for node in ast.parse(code[0]).body
        if isinstance(node, ast.Assign)
        for t in node.targets
        if isinstance(t, ast.Name)
    }
    assert assignments["RUN_SVM_TRAINING"].value is False
    assert "src.train.eye_svm" in code[3]
    assert "cuda" not in "\n".join(code)
    assert "dlcv-prepared-training" not in "\n".join(code)
