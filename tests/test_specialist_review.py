import json
import shutil
from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml

from src.demo import specialists as review
from src.eval.frozen_distraction import sha256


def video(path, frames=6):
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 25, (96, 96))
    assert writer.isOpened()
    for _ in range(frames):
        writer.write(np.full((96, 96, 3), 100, dtype=np.uint8))
    writer.release()


@pytest.fixture
def project(tmp_path):
    config_dir = tmp_path / "configs"
    config_dir.mkdir()
    for task, (key, ids) in review.TASKS.items():
        folder = tmp_path / "results" / task
        folder.mkdir(parents=True)
        (folder / "best.pt").write_bytes(task.encode())
        config = {"label_key": key, "class_ids": ids, "image_size": 128, "model": "efficientnet_b0"}
        (folder / "config.yaml").write_text(yaml.safe_dump(config))
        selected = {
            "model_dir": f"results/{task}",
            "checkpoint_sha256": sha256(folder / "best.pt"),
            "model": "efficientnet_b0",
            "image_size": 128,
        }
        if task == "eye_state":
            proposal = tmp_path / "cutoff.json"
            proposal.write_text(
                json.dumps({"threshold": 0.87, "checkpoint_sha256": selected["checkpoint_sha256"]})
            )
            selected.update(
                decision_threshold=0.87,
                threshold_proposal="cutoff.json",
                threshold_proposal_sha256=sha256(proposal),
            )
        (config_dir / f"selected_{task}_checkpoint.json").write_text(json.dumps(selected))
    face = tmp_path / "data/models/face_landmarker.task"
    face.parent.mkdir(parents=True)
    face.write_bytes(b"mock face asset")
    (config_dir / "video_demo.json").write_text(json.dumps({"face_model_sha256": sha256(face)}))
    source = tmp_path / "data/demo/input.mp4"
    video(source)
    return tmp_path, source


@pytest.fixture
def fakes(monkeypatch):
    calls = {t: 0 for t in review.TASKS}

    class Model:
        def __init__(self, folder, target, device):
            self.task = next(t for t, (k, _) in review.TASKS.items() if k == target)

        def probabilities(self, rgb):
            calls[self.task] += 1
            return [0.05, 0.9, 0.02, 0.02, 0.01] if self.task == "distraction" else [0.1, 0.9]

    class Cropper:
        def __init__(self, _):
            pass

        def locate(self, rgb, timestamp_ms):
            return {}, "no_face"

        def locate_person_roi(self, rgb, objects):
            return {}, "no_face"

        def close(self):
            pass

    monkeypatch.setattr(review, "Classifier", Model)
    monkeypatch.setattr(review, "FaceViews", Cropper)
    return calls


def test_frozen_eye_cutoff_not_argmax_and_missing_is_unknown():
    assert review.decide("eye_state", [0.2, 0.8], {"decision_threshold": 0.87})["label"] == 0
    assert review.decide("eye_state", [0.13, 0.87], {"decision_threshold": 0.87})["label"] == 0
    assert review.decide("eye_state", [0.12, 0.88], {"decision_threshold": 0.87})["label"] == 1
    assert review.decide("yawning", None, {})["label"] is None
    with pytest.raises(ValueError, match="Invalid"):
        review.decide("yawning", [float("nan"), 0.2], {})


def test_crops_are_different_views_and_missing_does_not_call_cue_models():
    observed = {}

    class Model:
        def __init__(self, task):
            self.task = task

        def probabilities(self, image):
            observed[self.task] = image.shape
            return [0.6, 0.4] if self.task != "distraction" else [0.6, 0.1, 0.1, 0.1, 0.1]

    models = {t: Model(t) for t in review.TASKS}
    selected = {t: {"decision_threshold": 0.87} for t in review.TASKS}
    rgb = np.zeros((120, 160, 3), dtype=np.uint8)
    review.predict_views(rgb, {"eye": (20, 30, 50, 40), "face": (10, 10, 90, 90)}, models, selected)
    assert observed == {
        "distraction": (120, 160, 3),
        "eye_state": (10, 30, 3),
        "yawning": (80, 80, 3),
    }
    observed.clear()
    predictions = review.predict_views(rgb, {}, models, selected)
    assert set(observed) == {"distraction"}
    assert predictions["eye_state"]["name"] == predictions["yawning"]["name"] == "Unknown"


def test_inspection_pins_current_selections_and_rejects_dmd(project):
    root, source = project
    plan = review.inspect(root, source)
    assert plan["ready"] and set(plan["selected"]) == set(review.TASKS)
    assert plan["selected"]["eye_state"]["decision_threshold"] == 0.87
    with pytest.raises(ValueError, match="held out"):
        review.inspect(root, root / "data/dmd/example.mp4")
    (root / "results/yawning/best.pt").write_bytes(b"changed")
    with pytest.raises(ValueError, match="checkpoint changed"):
        review.inspect(root, source)


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="FFmpeg unavailable")
def test_video_sampled_inference_keeps_frames_and_unknowns(project, fakes):
    root, source = project
    out = root / "output"
    summary = review.run_review(root, source, out, max_seconds=1, inference_fps=5)
    assert summary["complete"] and not summary["accuracy_scored"]
    assert summary["processed_frames"] == summary["decoded_preview_frames"] == 6
    assert summary["inference_samples"] == fakes["distraction"] == 2
    assert fakes["eye_state"] == fakes["yawning"] == 0
    assert summary["coverage"] == {"face": 0, "eye": 0}
    rows = [json.loads(line) for line in (out / "predictions.jsonl").read_text().splitlines()]
    assert all(not r["boxes"] and r["predictions"]["yawning"]["label"] is None for r in rows)
    with pytest.raises(ValueError, match="preserve"):
        review.run_review(root, source, out)


def test_image_has_no_temporal_or_accuracy_claim(project, fakes):
    root, _ = project
    source = root / "data/demo/input.jpg"
    cv2.imwrite(str(source), np.zeros((96, 96, 3), dtype=np.uint8))
    summary = review.run_review(root, source, root / "image_output")
    assert summary["kind"] == "image" and summary["complete"]
    assert not summary["temporal_cues_assessed"] and not summary["accuracy_scored"]
    assert fakes == {"distraction": 1, "eye_state": 0, "yawning": 0}
    assert Path(summary["preview"]).is_file()


def test_landmark_boxes_are_clamped_and_bad_points_unknown():
    points = np.full((478, 2), 0.5)
    for n, idx in enumerate([362, 385, 387, 263, 373, 380]):
        points[idx] = [0.1 + n * 0.02, 0.1 + n % 2 * 0.02]
    boxes = review.landmark_views(points, 160, 120)
    assert "eye" in boxes
    assert all(0 <= b[0] < b[2] <= 160 and 0 <= b[1] < b[3] <= 120 for b in boxes.values())
    assert review.landmark_views(np.zeros((10, 2)), 160, 120) == {}


def test_person_fallback_region_is_clamped_without_claiming_driver_identity():
    objects = [
        {"confidence": 0.9, "box": [0, 0, 100, 100]},
        {"confidence": 0.3, "box": [20, 20, 40, 40]},
    ]
    assert review.person_face_region(objects, 100, 100) == (0, 0, 100, 75)


def test_yawn_badge_is_visible_only_for_a_positive_prediction_without_rewriting_it():
    import copy

    predictions = {t: {"name": "Unknown", "label": None} for t in review.TASKS}
    blank = np.zeros((480, 640, 3), dtype=np.uint8)
    negative = blank.copy()
    review.overlay(negative, {}, predictions, None)
    predictions["yawning"] = {"name": "Yawn", "label": 1}
    saved = copy.deepcopy(predictions)
    positive = blank.copy()
    review.overlay(
        positive, {}, predictions, {t: 1 if t == "yawning" else None for t in review.TASKS}
    )
    assert predictions == saved
    assert np.any(positive[400:] != negative[400:])
    assert not negative[400:].any()


class FakeObjects:
    inference_fps = 5.0
    provenance = {"limitations": ["synthetic object detector test"]}

    def update(self, bgr, tracking):
        return [
            {
                "class_id": 0,
                "name": "person",
                "box": [0, 0, 90, 90],
                "confidence": 0.9,
                "track_id": 7 if tracking else None,
            }
        ]


def test_fallback_face_localization_does_not_invent_cue_predictions(project, fakes, monkeypatch):
    root, _ = project
    source = root / "data/demo/profile.jpg"
    cv2.imwrite(str(source), np.zeros((96, 96, 3), dtype=np.uint8))
    monkeypatch.setattr(
        review.FaceViews,
        "locate_person_roi",
        lambda *_a: ({"face": [10, 10, 70, 70]}, "person_roi_face_only_unverified_view"),
    )
    out = root / "fallback_output"
    result = review.run_review(root, source, out, object_detector=FakeObjects())
    stored = json.loads((out / "predictions.json").read_text())
    assert stored["boxes"]["face"] == [10, 10, 70, 70]
    assert stored["classification_boxes"] == {}
    assert result["predictions"]["eye_state"]["label"] is None
    assert result["predictions"]["yawning"]["label"] is None
    assert fakes == {"distraction": 1, "eye_state": 0, "yawning": 0}


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="FFmpeg unavailable")
def test_object_boxes_are_separate_from_raw_behavior_and_tracks_stay_in_logs(project, fakes):
    root, source = project
    out = root / "with_objects"
    summary = review.run_review(root, source, out, object_detector=FakeObjects())
    rows = [json.loads(line) for line in (out / "predictions.jsonl").read_text().splitlines()]
    assert rows and all(row["objects"][0]["track_id"] == 7 for row in rows)
    assert all(row["predictions"]["distraction"]["label"] == 1 for row in rows)
    assert all(row["predictions"]["eye_state"]["label"] is None for row in rows)
    assert summary["objects"]["track_ids"] == {"person": [7]}
    assert not summary["objects"]["behavior_predictions_changed"]
    with pytest.raises(ValueError, match="5 FPS"):
        review.run_review(
            root, source, root / "wrong_rate", inference_fps=10, object_detector=FakeObjects()
        )
