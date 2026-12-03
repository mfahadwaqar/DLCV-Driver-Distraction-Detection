import pytest

from src.eval.system_tests import CONDITIONS, gt_intervals, yawn_predictions


def test_gt_intervals_group_contiguous_sampled_frames():
    gt = {0: 0, 15: 1, 30: 1, 45: 1, 60: 0, 150: 1, 165: 1}
    iv = gt_intervals(gt, fps=30.0)
    assert [(l, round(s, 2), round(e, 2)) for l, s, e in iv] == [
        ("Yawning", 0.5, 2.0),
        ("Yawning", 5.0, 5.0 + 0.5 + 0.5),
    ]


def test_yawn_predictions_methods_and_unknown():
    row = lambda state, label, conf, faces=1, drow="Alert": {
        "rules_state": state, "faces": faces,
        "predictions": {"yawning": {"label": label, "confidence": conf}},
        "drowsiness": {"label": drow},
    }
    rows = [row(2, 0, 0.9), row(0, 1, 0.95, drow="Yawning"), row(None, None, None, faces=0, drow="Unknown")]
    cfg = {"yawn_min_confidence": 0.5}
    assert yawn_predictions(rows, "b1", cfg) == ["Yawn", "No yawn", "Unknown"]
    assert yawn_predictions(rows, "cnn", cfg) == ["No yawn", "Yawn", "Unknown"]
    assert yawn_predictions(rows, "proposed", cfg) == ["No yawn", "Yawn", "Unknown"]


def test_every_stress_condition_keeps_frame_shape_or_rotates():
    import numpy as np

    frame = np.full((540, 960, 3), 128, np.uint8)
    for name, fn in CONDITIONS.items():
        out = fn(frame)
        assert out.dtype == np.uint8
        assert out.shape == ((960, 540, 3) if "rotated" in name else (540, 960, 3)), name
