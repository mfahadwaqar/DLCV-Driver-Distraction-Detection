import pytest

from src.eval.image_test import score


def test_score_macro_f1_accuracy_and_support():
    truth = [0, 0, 1, 1, 5]
    pred = [0, 1, 1, 1, 5]
    s = score(truth, pred)
    assert s["n"] == 5 and s["accuracy"] == pytest.approx(0.8)
    assert s["per_class"]["Safe driving"]["recall"] == pytest.approx(0.5)
    assert s["per_class"]["Phone"]["precision"] == pytest.approx(2 / 3)
    assert s["per_class"]["Passenger"]["f1"] == pytest.approx(1.0)
    assert set(s["per_class"]) == {"Safe driving", "Phone", "Passenger"}  # only classes present
    assert s["macro_f1"] == pytest.approx((2 / 3 + 0.8 + 1.0) / 3)


def test_confusion_uses_all_five_classes():
    s = score([0, 1], [1, 1])
    assert len(s["confusion"]) == 5 and len(s["confusion"][0]) == 5
    assert s["confusion"][0][1] == 1
