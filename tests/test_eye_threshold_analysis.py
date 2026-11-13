import csv
import json

import numpy as np
import pytest
from sklearn.metrics import classification_report, confusion_matrix

from scripts.analyze_eye_validation_thresholds import (
    analyze,
    score_at,
    select_threshold,
    threshold_curve,
)


def test_threshold_curve_matches_brute_force_including_ties_and_endpoints():
    truth = np.array([0, 1, 0, 1, 0, 1])
    scores = np.array([0, 0.5, 0.5, 0.8, 0.8, 1])
    for point in threshold_curve(truth, scores):
        expected = score_at(truth, scores, point["threshold"])
        for key in point:
            assert point[key] == pytest.approx(expected[key])
    assert score_at(truth, scores, 0.5)["tp"] == 2
    assert score_at(truth, scores, 1)["tp"] == 0
    assert select_threshold(threshold_curve(truth, scores)) == select_threshold(
        list(reversed(threshold_curve(truth, scores)))
    )


@pytest.mark.parametrize(
    "truth,scores",
    [
        ([0, 1], [0.2, float("nan")]),
        ([0, 1], [-0.1, 0.9]),
        ([0, 0], [0.2, 0.3]),
        ([0, 1], [0.2]),
    ],
)
def test_invalid_labels_and_probabilities_are_rejected(truth, scores):
    with pytest.raises(ValueError):
        threshold_curve(truth, scores)


def make_validation(folder, scores):
    folder.mkdir()
    truth = [0, 0, 1, 1, 0, 0, 1, 1]
    rows = [
        {
            "dataset": "rt_bene",
            "subject_id": f"rt_bene:s{i // 4}",
            "path": f"s{i // 4}/{i}.png",
            "label_drowsiness": target,
        }
        for i, target in enumerate(truth)
    ]
    # Poison test entries demonstrate that only the validation part may be used.
    (folder / "used_splits.json").write_text(json.dumps({"val": rows, "test": None}))
    (folder / "test.json").write_text("NEVER READ THIS")
    (folder / "test_predictions.csv").write_text("NEVER READ THIS")
    (folder / "best.pt").write_bytes(b"synthetic checkpoint hash fixture, not model weights")
    guessed = [int(p > 0.5) for p in scores]
    metrics = classification_report(truth, guessed, output_dict=True, zero_division=0)
    (folder / "val.json").write_text(
        json.dumps(
            {
                "task": "eye-state",
                "dataset_scope": ["rt_bene"],
                "fast": False,
                "samples": len(truth),
                "macro_f1": metrics["macro avg"]["f1-score"],
                "confusion_matrix": confusion_matrix(truth, guessed).tolist(),
            }
        )
    )
    with (folder / "val_predictions.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["label", "prediction", "p_0", "p_1"])
        writer.writerows((y, pred, 1 - p, p) for y, pred, p in zip(truth, guessed, scores))


def test_analysis_uses_validation_only_and_preserves_weights_and_reports(tmp_path):
    candidate, baseline, output = (tmp_path / name for name in ("candidate", "baseline", "out"))
    make_validation(candidate, [0.4, 0.6, 0.7, 0.9, 0.2, 0.51, 0.8, 0.99])
    make_validation(baseline, [0.2, 0.4, 0.6, 0.7, 0.1, 0.3, 0.4, 0.9])
    before = {str(p): p.read_bytes() for root in (candidate, baseline) for p in root.iterdir()}
    summary = analyze(candidate, baseline, output)
    assert summary["split"] == "validation" and not summary["test_accessed"]
    assert not summary["training_performed"] and summary["driver_groups"] == 2
    assert summary["models"]["candidate"]["selected"]["macro_f1"] == 1
    assert len(summary["models"]["candidate"]["driver_transfer_diagnostic"]) == 2
    assert before == {
        str(p): p.read_bytes() for root in (candidate, baseline) for p in root.iterdir()
    }
    proposal = json.loads((output / "threshold_proposal.json").read_text())
    assert not proposal["test_accessed"] and "not deployed" in proposal["status"]
    with pytest.raises(ValueError, match="Preserve"):
        analyze(candidate, baseline, output)
