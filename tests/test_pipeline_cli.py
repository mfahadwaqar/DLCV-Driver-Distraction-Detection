import json

import cv2
import numpy as np
import pytest

from src.pipeline.cli import analyze

CONFIG = {
    "inference_fps": 5.0,
    "object_stride": 1,
    "max_width": 960,
    "fallback_fps": 25.0,
    "yawn_min_confidence": 0.7,
    "alert_on_unreliable": False,
    "rules": {"persist_seconds": 1.0},
    "fusion": {},
    "alerts": {
        "distraction": {"persist_seconds": 1.0, "max_gap_seconds": 0.75, "min_confidence": 0.0},
        "drowsiness": {"persist_seconds": 1.0, "max_gap_seconds": 0.75, "min_confidence": 0.0},
    },
}
SAFE = {
    "distraction": {"label": 0, "name": "Safe driving", "confidence": 0.9,
                    "probabilities": [0.9, 0.025, 0.025, 0.025, 0.025]},
    "eye_state": {"label": 0, "name": "Open eye", "confidence": 0.9, "probabilities": [0.9, 0.1]},
    "yawning": {"label": 0, "name": "No yawn", "confidence": 0.9, "probabilities": [0.9, 0.1]},
}
YAWN = {**SAFE, "yawning": {"label": 1, "name": "Yawn", "confidence": 0.95,
                            "probabilities": [0.05, 0.95]}}


def face(scale=1.0, seed=0):
    rng = np.random.default_rng(seed)
    pts = 0.5 + (rng.uniform(-0.2, 0.2, (478, 2))) * scale
    return {"points": pts, "matrix": np.eye(4)}


class FakeBackend:
    def __init__(self, faces=(), predictions=SAFE, objects=()):
        self._faces, self._predictions, self._objects = list(faces), predictions, list(objects)
        self.seen_boxes = []

    def faces(self, rgb, t_ms):
        return self._faces

    def predict(self, rgb, boxes):
        self.seen_boxes.append(boxes)
        return self._predictions

    def detect(self, bgr):
        return self._objects

    def close(self):
        pass


def write_video(path, frames=50, fps=25, size=(160, 120)):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    for i in range(frames):
        writer.write(np.full((size[1], size[0], 3), (i * 3) % 255, np.uint8))
    writer.release()
    return path


def test_blank_image_writes_unknown_summary(tmp_path):
    image = tmp_path / "blank.jpg"
    cv2.imwrite(str(image), np.zeros((120, 160, 3), np.uint8))
    result = analyze(image, tmp_path / "out", CONFIG, backend=FakeBackend())
    summary = json.loads((tmp_path / "out/summary.json").read_text())
    assert (tmp_path / "out/annotated.jpg").is_file()
    assert summary["kind"] == "image"
    assert summary["heads"]["distraction"]["labels"] == {"Unknown": 1}
    assert summary["heads"]["drowsiness"]["labels"] == {"Unknown": 1}
    assert result.summary == summary


def test_short_clip_has_no_alerts_and_latency_fields(tmp_path):
    video = write_video(tmp_path / "short.mp4", frames=10)
    result = analyze(video, tmp_path / "out", CONFIG, backend=FakeBackend(faces=[face()]))
    summary = result.summary
    assert summary["alerts"] == []
    assert summary["latency_ms"]["p50"] >= 0 and summary["latency_ms"]["p95"] >= summary["latency_ms"]["p50"]
    assert (tmp_path / "out/annotated.mp4").is_file()
    assert (tmp_path / "out/events.jsonl").is_file()


def test_sustained_yawn_raises_one_alert_and_closes_it(tmp_path):
    video = write_video(tmp_path / "yawn.mp4", frames=100)  # 4 s
    result = analyze(video, tmp_path / "out", CONFIG,
                     backend=FakeBackend(faces=[face()], predictions=YAWN))
    alerts = [a for a in result.summary["alerts"] if a["label"] == "Yawning"]
    assert len(alerts) == 1 and alerts[0]["start"] == pytest.approx(1.0, abs=0.25)
    assert alerts[0]["end"] is not None


def test_zero_fps_metadata_uses_fallback_with_monotonic_timestamps(tmp_path, monkeypatch):
    video = write_video(tmp_path / "v.mp4", frames=30)
    real = cv2.VideoCapture

    class ZeroFps:
        def __init__(self, *a):
            self.cap = real(*a)

        def get(self, prop):
            return 0.0 if prop == cv2.CAP_PROP_FPS else self.cap.get(prop)

        def __getattr__(self, name):
            return getattr(self.cap, name)

    monkeypatch.setattr(cv2, "VideoCapture", ZeroFps)
    result = analyze(video, tmp_path / "out", CONFIG, backend=FakeBackend(faces=[face()]))
    times = [row["t"] for row in result.rows]
    assert result.summary["fps_assumed"] is True
    assert times == sorted(times) and len(set(times)) == len(times)


def test_two_faces_uses_larger_driver_face_only(tmp_path):
    image = tmp_path / "two.jpg"
    cv2.imwrite(str(image), np.zeros((240, 320, 3), np.uint8))
    backend = FakeBackend(faces=[face(0.3, seed=1), face(1.0, seed=2)], predictions=YAWN)
    result = analyze(image, tmp_path / "out", CONFIG, backend=backend)
    assert result.summary["faces_seen_max"] == 2
    big = backend.seen_boxes[0]["face"]
    assert (big[2] - big[0]) > 0.3 * 320  # the large face was cropped, not the small one


def test_unreadable_source_raises_clear_error(tmp_path):
    bad = tmp_path / "x.mp4"
    bad.write_bytes(b"not a video")
    with pytest.raises(ValueError, match="Cannot open"):
        analyze(bad, tmp_path / "out", CONFIG, backend=FakeBackend())


def test_pose_baseline_ignores_constant_offset_but_sees_a_drop():
    from src.pipeline.observe import Pipeline

    cfg = {**CONFIG, "pose_baseline_seconds": 30, "rules": {"persist_seconds": 0.0, "pitch": 20.0, "yaw": 15.0}}
    pipe = Pipeline(None, cfg)
    base = {"ear": 0.3, "mar": 0.1}
    states = []
    for i in range(20):  # steady -35 deg pitch: camera angle, not nodding
        v = {**base, "pitch": -35.0, "yaw": 5.0}
        states.append(pipe._relative_pose(i * 0.5, v)["pitch"])
    assert max(abs(x) for x in states[3:]) < 1e-6
    v = {**base, "pitch": -65.0, "yaw": 5.0}  # sudden 30 deg drop
    assert pipe._relative_pose(10.0, v)["pitch"] < -20


def test_rule_gap_limit_follows_the_sampling_interval():
    from src.pipeline.observe import Pipeline

    pipe = Pipeline(None, {**CONFIG, "inference_fps": 2.0})
    assert pipe.rules.t.max_gap_seconds >= 2.5 / 2.0  # 0.5 s samples must not look like gaps
    fast = Pipeline(None, {**CONFIG, "inference_fps": 10.0})
    assert fast.rules.t.max_gap_seconds >= 0.5


def test_absurd_fps_metadata_uses_fallback(tmp_path, monkeypatch):
    video = write_video(tmp_path / "v.mp4", frames=20)
    real = cv2.VideoCapture

    class Thousand:
        def __init__(self, *a):
            self.cap = real(*a)

        def get(self, prop):
            return 1000.0 if prop == cv2.CAP_PROP_FPS else self.cap.get(prop)

        def __getattr__(self, name):
            return getattr(self.cap, name)

    monkeypatch.setattr(cv2, "VideoCapture", Thousand)
    result = analyze(video, tmp_path / "out", CONFIG, backend=FakeBackend(faces=[face()]))
    assert result.summary["fps_assumed"] is True and result.summary["fps"] == 25.0


def test_video_handle_released_when_a_step_fails(tmp_path):
    class Exploding(FakeBackend):
        def predict(self, rgb, boxes):
            raise RuntimeError("model failure")

    video = write_video(tmp_path / "v.mp4", frames=10)
    with pytest.raises(RuntimeError):
        analyze(video, tmp_path / "out", CONFIG, backend=Exploding(faces=[face()]))
    video.unlink()  # fails on Windows if the capture handle were still open


def _passenger_run(no_alert):
    from src.pipeline.observe import Pipeline

    cfg = {**CONFIG, "no_alert_labels": no_alert, "fusion": {"classifier_reliable_prob": 0.5}}
    pipe = Pipeline(None, cfg)
    preds = {
        **SAFE,
        "distraction": {"label": 5, "name": "Talking to passenger", "confidence": 0.95,
                        "probabilities": [0.01, 0.01, 0.01, 0.02, 0.95]},
    }
    people = [
        {"name": "person", "box": [100, 50, 400, 450], "confidence": 0.9, "track_id": None},
        {"name": "person", "box": [500, 60, 760, 430], "confidence": 0.8, "track_id": None},
    ]
    values = {"ear": 0.3, "mar": 0.1, "pitch": 0.0, "yaw": 0.0}
    events = []
    for i in range(12):
        events += pipe.decide(i * 0.5, True, values, preds, people)["events"]
    return [e for e in events if e["head"] == "distraction"]


def test_passenger_can_be_shown_but_never_alerted():
    assert any(e["label"] == "Talking to passenger" for e in _passenger_run([]))
    assert _passenger_run(["Other object", "Talking to passenger"]) == []


def test_drowsiness_priority_and_evidence_modes():
    from src.pipeline.observe import drowsiness_decision

    def preds(eye, yawn, yconf=0.9):
        return {
            "eye_state": {"label": eye, "confidence": 0.9},
            "yawning": {"label": yawn, "confidence": yconf},
        }

    both = preds(1, 1)
    assert drowsiness_decision(True, both, 0, 0.5)[0] == "Eyes closed"  # default order
    assert drowsiness_decision(True, both, 0, 0.5, yawn_first=True)[0] == "Yawning"
    # rule-only yawn is ignored when yawning must come from the model alone
    assert drowsiness_decision(True, preds(0, 0), 2, 0.5, evidence="either", yawn_evidence="cnn")[0] == "Alert"
    assert drowsiness_decision(True, preds(0, 0), 2, 0.5, evidence="either")[0] == "Yawning"
    # but the rule still adds closed-eye evidence in "either" mode
    assert drowsiness_decision(True, preds(0, 0), 1, 0.5, evidence="either", yawn_evidence="cnn")[0] == "Eyes closed"
    assert drowsiness_decision(False, both, 2, 0.5)[0] == "Unknown"


def test_progress_callback_reports_increasing_fractions(tmp_path):
    video = write_video(tmp_path / "p.mp4", frames=50)
    seen = []
    analyze(video, tmp_path / "out", CONFIG, backend=FakeBackend(faces=[face()]), progress=seen.append)
    assert seen and seen == sorted(seen)
    assert 0 < seen[0] <= 1 and seen[-1] == pytest.approx(1.0, abs=0.05)


def test_progress_callback_for_image(tmp_path):
    image = tmp_path / "i.jpg"
    cv2.imwrite(str(image), np.zeros((60, 80, 3), np.uint8))
    seen = []
    analyze(image, tmp_path / "out2", CONFIG, backend=FakeBackend(), progress=seen.append)
    assert seen == [1.0]
