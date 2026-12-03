import pytest

from src.pipeline.fusion import Decision, FusionConfig, fuse_distraction


def box(name, xyxy, confidence=0.9):
    return {"name": name, "box": list(xyxy), "confidence": confidence, "track_id": None}


DRIVER = box("person", (100, 50, 400, 450))
PASSENGER = box("person", (500, 60, 760, 430))
DUPLICATE_DRIVER = box("person", (110, 60, 410, 440))


def probs(**kw):
    base = {0: 0.0, 1: 0.0, 2: 0.0, 3: 0.0, 5: 0.0}
    base.update({int(k[1:]): v for k, v in kw.items()})
    return base


def test_passenger_without_second_person_is_unknown():
    d = fuse_distraction(probs(c5=0.97, c0=0.03), [DRIVER], True, False)
    assert d.label == "Unknown" and not d.reliable
    assert any("no second person" in e for e in d.evidence)


def test_passenger_with_second_distinct_person():
    d = fuse_distraction(probs(c5=0.9, c0=0.1), [DRIVER, PASSENGER], True, False)
    assert d.label == "Talking to passenger" and d.reliable


def test_duplicate_driver_boxes_not_a_passenger():
    d = fuse_distraction(probs(c5=0.9, c0=0.1), [DRIVER, DUPLICATE_DRIVER], True, False)
    assert d.label == "Unknown"


def test_phone_confirmed_by_box():
    phone = box("cell phone", (300, 100, 340, 160))
    d = fuse_distraction(probs(c1=0.8, c0=0.2), [DRIVER, phone], True, False)
    assert d.label == "Cell Phone Usage" and d.reliable


def test_phone_classifier_only_is_unreliable():
    d = fuse_distraction(probs(c1=0.8, c0=0.2), [DRIVER], True, False)
    assert d.label == "Cell Phone Usage" and not d.reliable


def test_phone_box_far_from_driver_is_not_evidence():
    phone = box("cell phone", (600, 400, 640, 440))
    d = fuse_distraction(probs(c1=0.8, c0=0.2), [DRIVER, phone], True, False)
    assert not d.reliable


def test_bottle_box_supports_drinking():
    bottle = box("bottle", (250, 120, 290, 200))
    d = fuse_distraction(probs(c2=0.4, c0=0.6), [DRIVER, bottle], True, False)
    assert d.label == "Eating or drinking" and d.reliable


def test_nothing_observed_is_unknown():
    d = fuse_distraction(probs(c0=0.9, c1=0.1), [], False, False)
    assert d.label == "Unknown" and not d.reliable


def test_side_view_without_landmark_face_still_uses_classifier():
    d = fuse_distraction(probs(c0=0.9, c1=0.1), [DRIVER], False, False)
    assert d.label == "Safe driving"


def test_head_turned_gives_gaze_off_road():
    d = fuse_distraction(probs(c0=0.9, c3=0.1), [DRIVER], True, True)
    assert d.label == "Gaze off road"
    assert any("head" in e for e in d.evidence)


def test_object_action_beats_head_turn():
    phone = box("cell phone", (300, 100, 340, 160))
    d = fuse_distraction(probs(c1=0.9, c0=0.1), [DRIVER, phone], True, True)
    assert d.label == "Cell Phone Usage"


def test_other_object_without_any_box_is_unreliable():
    d = fuse_distraction(probs(c3=0.95, c0=0.05), [DRIVER], True, False)
    assert d.label == "Other object" and not d.reliable


def test_invalid_probabilities_rejected():
    with pytest.raises(ValueError):
        fuse_distraction({0: 2.0}, [], True, False)
    assert isinstance(Decision("Safe driving", 0.9, [], True), Decision)
    assert FusionConfig().second_person_max_iou < 1


def test_confident_in_domain_classifier_can_be_trusted_without_a_box():
    cfg = FusionConfig(classifier_reliable_prob=0.8)
    d = fuse_distraction(probs(c1=0.9, c0=0.1), [DRIVER], True, False, cfg)
    assert d.label == "Cell Phone Usage" and d.reliable
    weak = fuse_distraction(probs(c1=0.6, c0=0.4), [DRIVER], True, False, cfg)
    assert not weak.reliable


def test_confident_passenger_still_needs_a_second_person():
    cfg = FusionConfig(classifier_reliable_prob=0.5)
    d = fuse_distraction(probs(c5=0.99, c0=0.01), [DRIVER], True, False, cfg)
    assert d.label == "Unknown" and not d.reliable
