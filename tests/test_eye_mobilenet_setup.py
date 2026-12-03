import ast

import torch
import yaml
from test_eye_state_transfer import eye_fixture

from scripts.build_eye_mobilenet_bundle import notebook
from src.data.manifest import load_manifest
from src.data.mrl import ImageDataset
from src.data.splits import saved_splits
from src.train import phase1


def test_pretrained_mobilenet_recipe_trains_eye_task_without_test_images(tmp_path, monkeypatch):
    manifest = eye_fixture(tmp_path)
    parts = saved_splits(load_manifest(manifest), tmp_path / "splits.json")
    forbidden = {r["path"] for r in parts["test"]}
    original = ImageDataset.__getitem__

    def guard(self, index):
        assert self.rows[index]["path"] not in forbidden
        return original(self, index)

    def tiny(classes, pretrained, model_name):
        assert classes == 2 and pretrained is True and model_name == "mobilenet_v3_small"
        return torch.nn.Sequential(
            torch.nn.AdaptiveAvgPool2d(1), torch.nn.Flatten(), torch.nn.Linear(3, 2)
        )

    monkeypatch.setattr(ImageDataset, "__getitem__", guard)
    monkeypatch.setattr(phase1, "build_baseline", tiny)
    from pathlib import Path

    config = yaml.safe_load(
        (
            Path(__file__).resolve().parents[1] / "configs/rt_bene_mobilenet_pretrained.yaml"
        ).read_text()
    )
    config.update(epochs=1, batch_size=2, num_workers=0, image_size=64)
    result = phase1.train(
        config, tmp_path, tmp_path / "out", tmp_path / "splits.json", manifest=manifest
    )
    assert result["model"] == "mobilenet_v3_small" and not result["test_evaluated"]
    assert (tmp_path / "out/last.pt").is_file() and not (tmp_path / "out/test.json").exists()


def test_new_notebook_keeps_old_notebooks_and_runs_threshold_review():
    nb = notebook(
        {"source_tree_sha256": "source", "manifest_sha256": "manifest", "split_sha256": "split"}
    )
    code = [c["source"] for c in nb["cells"] if c["cell_type"] == "code"]
    for i, source in enumerate(code):
        compile(source, f"mobile-cell-{i}", "exec")
    controls = {
        t.id: n.value
        for n in ast.parse(code[0]).body
        if isinstance(n, ast.Assign)
        for t in n.targets
        if isinstance(t, ast.Name)
    }
    assert controls["RUN_MOBILENET_TRAINING"].value is False
    assert controls["FAST_RUN"].value is False
    assert "dlcv-prepared-training" in code[1]
    assert (
        "mobilenet_v3_small" not in code[1]
    )  # selected from the pinned YAML, not a copied payload.
    assert "analyze(" in code[3] and "validation_recommendation.json" in code[3]
    assert '"assets/parent_reference/' in code[1]


def test_post_training_comparison_runs_without_new_inference(tmp_path):
    import json

    from test_eye_threshold_analysis import make_validation

    from scripts.analyze_eye_validation_thresholds import select_threshold, threshold_curve

    run = tmp_path / "run"
    run.mkdir()
    make_validation(run / "model", [0.1, 0.2, 0.8, 0.9, 0.1, 0.2, 0.8, 0.9])
    (run / "model/summary.json").write_text("{}")
    reference = tmp_path / ".cache/eye_mobilenet_reference"
    reference.parent.mkdir()
    baseline_scores = [0.2, 0.7, 0.6, 0.8, 0.1, 0.6, 0.3, 0.9]
    make_validation(reference, baseline_scores)
    parent = select_threshold(threshold_curve([0, 0, 1, 1, 0, 0, 1, 1], baseline_scores))
    marker = {
        "source_tree_sha256": "source",
        "manifest_sha256": "manifest",
        "split_sha256": "split",
        "parent_validation": parent,
    }
    source = notebook(marker)["cells"][7]["source"]
    source = source[source.index('\nif RUN_MOBILENET_TRAINING and "MOBILENET_RUN_DIR"') :]
    packaged = []
    ns = {
        "RUN_MOBILENET_TRAINING": True,
        "MOBILENET_RUN_DIR": run,
        "ON_KAGGLE": False,
        "code": tmp_path,
        "marker": marker,
        "json": json,
        "package_mobilenet_results": packaged.append,
    }
    exec(source, ns)
    recommendation = json.loads((run / "validation_recommendation.json").read_text())
    assert recommendation["validation_selection"] == "mobilenet"
    assert not recommendation["active_model_changed"] and not recommendation["test_accessed"]
    assert packaged == [run]
