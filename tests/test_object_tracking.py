from types import SimpleNamespace

import pytest
import torch

from src.demo.objects import ObjectTracker, object_records, summarize_objects


def result(ids):
    return SimpleNamespace(
        orig_shape=(100, 200),
        boxes=SimpleNamespace(
            xyxy=torch.tensor([[-5.0, 5.0, 201.0, 110.0]]),
            cls=torch.tensor([67.0]),
            conf=torch.tensor([0.9]),
            id=torch.tensor(ids) if ids is not None else None,
        ),
    )


def test_image_has_no_invented_track_id_and_boxes_are_clamped():
    image = object_records(result([7.0]), {67: "cell phone"}, tracking=False)
    assert image[0]["track_id"] is None
    assert image[0]["box"] == [0, 5, 200, 100]
    video = object_records(result([7.0]), {67: "cell phone"}, tracking=True)
    assert video[0]["track_id"] == 7
    assert object_records(result(None), {67: "cell phone"}, tracking=True)[0]["track_id"] is None


def test_invalid_detector_results_fail_instead_of_drawing_fake_boxes():
    with pytest.raises(ValueError, match="unexpected class"):
        object_records(result(None), {0: "person"}, False)
    broken = result(None)
    broken.boxes.xyxy[0, 0] = float("nan")
    with pytest.raises(ValueError, match="nonfinite"):
        object_records(broken, {67: "cell phone"}, False)


def test_summary_counts_observations_not_people_and_never_rewrites_behavior():
    records = object_records(result([7.0]), {67: "cell phone"}, True)
    summary = summarize_objects([records, records, []])
    assert summary["detection_observations"] == {"cell phone": 2}
    assert summary["track_ids"] == {"cell phone": [7]}
    assert not summary["accuracy_scored"] and not summary["behavior_predictions_changed"]


def test_same_model_uses_detailed_image_detection_and_lower_cost_video_tracking():
    calls = []

    class Model:
        def predict(self, **kwargs):
            calls.append(("predict", kwargs))
            return [SimpleNamespace(boxes=None)]

        def track(self, **kwargs):
            calls.append(("track", kwargs))
            return [SimpleNamespace(boxes=None)]

    tracker = ObjectTracker.__new__(ObjectTracker)
    tracker.model = Model()
    tracker.names = {0: "person"}
    tracker.provenance = dict(
        image_size=640,
        still_image_size=960,
        confidence=0.25,
        iou=0.7,
        class_ids=[0],
        max_detections=20,
        device="cpu",
        tracker_path="pinned.yaml",
    )
    assert tracker.update(None, False) == tracker.update(None, True) == []
    assert calls[0][0] == "predict" and calls[0][1]["imgsz"] == 960
    assert calls[1][0] == "track" and calls[1][1]["imgsz"] == 640
    assert calls[1][1]["persist"] and calls[1][1]["tracker"] == "pinned.yaml"
