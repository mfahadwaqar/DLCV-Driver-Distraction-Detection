"""Joint-label masking, immutable partitions and completed-epoch resume proof."""

import copy
import csv
import json
from pathlib import Path

import pytest
import torch
import yaml
from PIL import Image
from torch import nn

from scripts.build_shared_driver_bundle import notebook
from src.data.manifest import load_manifest
from src.data.splits import fingerprint
from src.models.shared_driver import HEAD_SIZES, SharedDriverCNN
from src.train import shared_driver as joint
from src.train.hard_negatives import sha256


class TinyShared(nn.Module):
    def __init__(self, pretrained=False):
        super().__init__()
        self.encoder = nn.Sequential(nn.Flatten(), nn.Linear(3 * 8 * 8, 8), nn.ReLU())
        self.heads = nn.ModuleDict({t: nn.Linear(8, n) for t, n in HEAD_SIZES.items()})

    def forward(self, images):
        features = self.encoder(images)
        return {t: h(features) for t, h in self.heads.items()}


@pytest.fixture
def prepared(tmp_path):
    config = yaml.safe_load(Path("configs/shared_driver.yaml").read_text())
    config.update(
        image_size=8,
        batch_size=8,
        epochs=3,
        num_workers=0,
        pretrained=False,
        early_stopping_patience=3,
    )
    locations = {}
    for task in joint.TASKS:
        spec = config["sources"][task]
        root = tmp_path / task
        root.mkdir()
        records = []
        for split in ("train", "val", "test"):
            for n, label in enumerate(joint.CLASS_IDS[task]):
                name = f"{split}_{n}.png"
                row = dict(
                    path=name,
                    subject_id=split,
                    dataset=spec["dataset"],
                    label_distraction=-1,
                    label_drowsiness=-1,
                    label_yawning=-1,
                    metadata="{}",
                )
                row[joint.LABEL_KEYS[task]] = label
                records.append(row)
                # Deliberately no test image files. Training must not decode them.
                if split != "test":
                    Image.new("RGB", (8, 8), (n * 35, 64, 180)).save(root / name)
        manifest = root / "manifest.csv"
        with manifest.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
        rows = load_manifest(manifest)
        splits = root / "splits.json"
        splits.write_text(
            json.dumps(
                {
                    "seed": 42,
                    "fractions": [0.7, 0.15, 0.15],
                    "fingerprint": fingerprint(rows),
                    "splits": {
                        s: [r for r in rows if r["subject_id"].endswith(":" + s)]
                        for s in ("train", "val", "test")
                    },
                }
            )
        )
        spec.update(manifest_sha256=sha256(manifest), splits_sha256=sha256(splits))
        locations[task] = {"root": str(root), "splits": str(splits)}
    return config, locations


def test_real_shared_forward_and_bn():
    torch.set_num_threads(2)
    model = SharedDriverCNN(False).train()
    assert not any(m.training for m in model.encoder.modules() if isinstance(m, nn.BatchNorm2d))
    output = model(torch.zeros(2, 3, 64, 64))
    assert {t: list(v.shape) for t, v in output.items()} == {
        t: [2, n] for t, n in HEAD_SIZES.items()
    }
    output["yawning"].sum().backward()
    assert model.encoder.features[0][0].weight.grad is not None


def test_missing_labels_do_not_train_other_heads(prepared):
    config, locations = prepared
    sources = joint.load_sources(config, locations)
    data = joint.SharedSamples(sources, "train", 8)
    sample = data[0]
    assert sample["targets"].tolist() == [0, -1, -1]
    outputs = {t: torch.randn(1, n, requires_grad=True) for t, n in HEAD_SIZES.items()}
    loss = joint.joint_loss(
        outputs, sample["targets"].unsqueeze(0), {t: torch.ones(n) for t, n in HEAD_SIZES.items()}
    )
    loss.backward()
    assert outputs["distraction"].grad.abs().sum() > 0
    assert outputs["eye_state"].grad is None and outputs["yawning"].grad is None
    report = joint.readiness(sources)
    assert report["supported_prototype_ready"] and not report["full_proposal_ready"]
    for task in joint.TASKS:
        mass = sum(w for (t, _), w in zip(data.entries, data.weights) if t == task)
        assert mass == pytest.approx(1)


def test_wrong_split_or_test_flag_rejected(prepared):
    config, locations = prepared
    changed = copy.deepcopy(config)
    changed["evaluate_test"] = True
    with pytest.raises(ValueError, match="no test"):
        joint.load_sources(changed, locations)
    split = Path(locations["yawning"]["splits"])
    split.write_text(split.read_text() + "\n")
    with pytest.raises(ValueError, match="do not resplit"):
        joint.load_sources(config, locations)


def test_resume_exact_and_no_test_images(prepared, tmp_path, monkeypatch):
    config, locations = prepared
    monkeypatch.setattr(joint, "SharedDriverCNN", TinyShared)
    full, interrupted, resumed = (tmp_path / n for n in ("full", "interrupted", "resumed"))
    joint.train(config, locations, full, "test-source", device="cpu")
    save = joint.atomic_save

    def stop_after_first_epoch(value, path):
        save(value, path)
        if path.name == "last.pt" and value["epoch"] == 1:
            raise RuntimeError("simulated interruption after checkpoint")

    monkeypatch.setattr(joint, "atomic_save", stop_after_first_epoch)
    with pytest.raises(RuntimeError, match="simulated"):
        joint.train(config, locations, interrupted, "test-source", device="cpu")
    monkeypatch.setattr(joint, "atomic_save", save)
    joint.train(config, locations, resumed, "test-source", "cpu", interrupted / "last.pt")
    a, b = (torch.load(p / "last.pt", weights_only=True) for p in (full, resumed))
    assert a["epoch"] == b["epoch"] == 3
    for key in a["model"]:
        assert torch.equal(a["model"][key], b["model"][key]), key
    assert [h["mean_macro_f1"] for h in a["history"]] == [h["mean_macro_f1"] for h in b["history"]]
    assert json.loads((resumed / "summary.json").read_text())["test_images_scored"] is False
    for task in joint.TASKS:
        with (resumed / f"val_{task}_predictions.csv").open() as stream:
            predictions = list(csv.DictReader(stream))
        assert all(":val" in row["subject_id"] for row in predictions)
    with pytest.raises(ValueError, match="source/config/data differ"):
        joint.train(
            config, locations, tmp_path / "bad", "different-source", "cpu", interrupted / "last.pt"
        )


def test_notebook_disabled_and_preserves_scope():
    nb = notebook({"source_tree_sha256": "test"})
    controls = nb["cells"][1]["source"]
    assert "RUN_TRAINING = False" in controls
    text = "\n".join(c["source"] for c in nb["cells"])
    for phrase in (
        "DLCV Prepared Training",
        "DLCV YawDD Training",
        "last.pt",
        "shared_driver_results.zip",
        "not a completed four-state",
    ):
        assert phrase in text
