"""Per-frame observation: landmarks, specialists, object evidence, rules, fusion, alerts."""

import time
from collections import deque
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

from src.demo.specialists import landmark_views
from src.models.rules import (
    TemporalRules,
    Thresholds,
    eye_aspect_ratio,
    mouth_aspect_ratio,
    pitch_degrees,
    yaw_degrees,
)
from src.pipeline.alerts import AlertTracker
from src.pipeline.fusion import FusionConfig, fuse_distraction

DISTRACTION_IDS = [0, 1, 2, 3, 5]
RIGHT_EYE = [33, 160, 158, 133, 153, 144]
LEFT_EYE = [362, 385, 387, 263, 373, 380]
MOUTH = [78, 82, 13, 312, 308, 317, 14, 87]
ROOT = Path(__file__).resolve().parents[2]
NO_VALUES = {"ear": None, "mar": None, "pitch": None, "yaw": None}


def _face_area(face, width, height):
    pts = np.asarray(face["points"]) * [width, height]
    return float(np.prod(pts.max(0) - pts.min(0)))


def measure(face, width, height):
    """EAR/MAR/pitch/yaw for one face; all None if they cannot be computed."""
    pts = np.asarray(face["points"], dtype=float) * [width, height]
    try:
        return {
            "ear": (eye_aspect_ratio(pts[RIGHT_EYE]) + eye_aspect_ratio(pts[LEFT_EYE])) / 2,
            "mar": mouth_aspect_ratio(pts[MOUTH]),
            "pitch": pitch_degrees(face["matrix"]),
            "yaw": yaw_degrees(face["matrix"]),
        }
    except (ValueError, IndexError, ZeroDivisionError):
        return dict(NO_VALUES)


def drowsiness_decision(
    face_found,
    predictions,
    rules_state,
    yawn_min_confidence,
    evidence="cnn",
    yawn_evidence=None,
    yawn_first=False,
):
    """evidence (eyes) / yawn_evidence: "cnn" = trained model only, "either" = model OR
    landmark rule, "both" = model AND rule. yawn_evidence defaults to evidence. With
    yawn_first the Yawning label outranks Eyes closed (eyes squint during a yawn and the
    ground truth convention is yawning first). Head nodding always comes from the pitch rule."""
    if not face_found:
        return "Unknown", 0.0
    eye, yawn = predictions["eye_state"], predictions["yawning"]
    yawn_evidence = yawn_evidence or evidence
    cnn_closed = eye["label"] == 1
    cnn_yawn = yawn["label"] == 1 and yawn["confidence"] >= yawn_min_confidence
    rule_closed, rule_yawn = rules_state == 1, rules_state == 2

    def combine(mode, model, rule):
        return model or rule if mode == "either" else (model and rule if mode == "both" else model)

    closed, yawning = combine(evidence, cnn_closed, rule_closed), combine(yawn_evidence, cnn_yawn, rule_yawn)
    closed_result = ("Eyes closed", eye["confidence"] if cnn_closed else 1.0)
    yawn_result = ("Yawning", yawn["confidence"] if cnn_yawn else 1.0)
    for active, result in ((yawning, yawn_result), (closed, closed_result)) if yawn_first else (
        (closed, closed_result),
        (yawning, yawn_result),
    ):
        if active:
            return result
    if rules_state == 3:
        return "Head nodding", 1.0
    if eye["label"] is None and yawn["label"] is None and rules_state is None:
        return "Unknown", 0.0
    return "Alert", min(c for c in (eye["confidence"], yawn["confidence"]) if c is not None)


class Pipeline:
    def __init__(self, backend, config):
        self.backend, self.cfg = backend, config
        thresholds = replace(Thresholds(), **config.get("rules", {}))
        if config.get("inference_fps"):
            # A gap limit shorter than the sampling interval would reset persistence and
            # PERCLOS on every sample.
            thresholds = replace(
                thresholds,
                max_gap_seconds=max(thresholds.max_gap_seconds, 2.5 / config["inference_fps"]),
            )
        self.rules = TemporalRules(thresholds)
        self.fusion = FusionConfig(**config.get("fusion", {}))
        self.trackers = {
            head: AlertTracker(**config["alerts"][head]) for head in ("distraction", "drowsiness")
        }
        self.sample_index = 0
        self.objects = []
        self.pose_history = deque()  # (t, pitch, yaw) for the rolling per-driver baseline

    def step(self, bgr, t):
        began = time.perf_counter()
        height, width = bgr.shape[:2]
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        faces = self.backend.faces(rgb, int(t * 1000))
        driver = max(faces, key=lambda f: _face_area(f, width, height)) if faces else None
        values = measure(driver, width, height) if driver else dict(NO_VALUES)
        boxes = landmark_views(driver["points"], width, height) if driver else {}
        predictions = self.backend.predict(rgb, boxes)
        if self.sample_index % max(1, self.cfg.get("object_stride", 1)) == 0:
            self.objects = self.backend.detect(bgr)
        self.sample_index += 1
        out = self.decide(t, driver is not None, values, predictions, self.objects)
        return {
            "t": t,
            "faces": len(faces),
            "boxes": boxes,
            "objects": self.objects,
            "predictions": predictions,
            **values,
            "eye": predictions["eye_state"]["name"],
            "yawn": predictions["yawning"]["name"],
            **out,
            "latency_ms": 1000 * (time.perf_counter() - began),
        }

    def _relative_pose(self, t, values):
        """Pitch/yaw relative to this driver's recent median, so a fixed camera angle or
        seating position is not read as nodding or a head turn. Disabled when
        pose_baseline_seconds is 0."""
        window = self.cfg.get("pose_baseline_seconds", 0)
        if not window or values["pitch"] is None or values["yaw"] is None:
            return values
        self.pose_history.append((t, values["pitch"], values["yaw"]))
        while self.pose_history[0][0] < t - window:
            self.pose_history.popleft()
        if len(self.pose_history) < 3:
            return values
        pitch0 = float(np.median([h[1] for h in self.pose_history]))
        yaw0 = float(np.median([h[2] for h in self.pose_history]))
        return {**values, "pitch": values["pitch"] - pitch0, "yaw": values["yaw"] - yaw0}

    def decide(self, t, driver_found, values, predictions, objects):
        """Pure decision logic from cached observations; also used to replay stored rows."""
        state = self.rules.update(t, **self._relative_pose(t, values))["state"]
        probs = dict(zip(DISTRACTION_IDS, predictions["distraction"]["probabilities"], strict=True))
        decision = fuse_distraction(probs, objects, driver_found, state == 4, self.fusion)
        action_only = fuse_distraction(probs, objects, driver_found, False, self.fusion)
        drowsy_label, drowsy_conf = drowsiness_decision(
            driver_found,
            predictions,
            state,
            self.cfg["yawn_min_confidence"],
            self.cfg.get("drowsiness_evidence", "cnn"),
            self.cfg.get("yawn_evidence"),
            self.cfg.get("yawn_first", False),
        )
        allow_unreliable = self.cfg.get("alert_on_unreliable", False)
        events = []
        for head, label, conf, ok in (
            ("distraction", decision.label, decision.confidence, decision.reliable or allow_unreliable),
            ("drowsiness", drowsy_label, drowsy_conf, True),
        ):
            if label in self.cfg.get("no_alert_labels", []):
                ok = False  # shown on screen, never raised as an alert
            for event in self.trackers[head].update(t, label if ok else None, conf):
                events.append({"head": head, "kind": event.kind, "label": event.label, "t": event.t})
        return {
            "rules_state": state,
            "distraction": {
                "label": decision.label,
                "confidence": decision.confidence,
                "reliable": decision.reliable,
                "evidence": decision.evidence,
                "raw": predictions["distraction"]["name"],
            },
            "drowsiness": {"label": drowsy_label, "confidence": drowsy_conf},
            "action": {"label": action_only.label, "reliable": action_only.reliable},
            "events": events,
        }

    def close(self, t):
        return [
            {"head": head, "kind": e.kind, "label": e.label, "t": e.t}
            for head, tracker in self.trackers.items()
            for e in tracker.close(t)
        ]


class RealBackend:
    """MediaPipe landmarks + frozen specialists + YOLO objects. Heavy imports are lazy."""

    def __init__(self, project=ROOT, config=None, mode="video"):
        import mediapipe as mp
        from mediapipe.tasks import python
        from mediapipe.tasks.python import vision

        from src.demo.objects import ObjectTracker
        from src.demo.run import Classifier
        from src.demo.specialists import TASKS
        from src.eval.frozen_distraction import read_json, within

        self.mp, self.mode, self.last_ms = mp, mode, -1
        project = Path(project).resolve()
        self.selected = {
            task: read_json(project / f"configs/selected_{task}_checkpoint.json") for task in TASKS
        }
        override = (config or {}).get("distraction_model_dir")
        self.models = {
            task: Classifier(
                within(project, override if task == "distraction" and override else sel["model_dir"]),
                TASKS[task][0],
                "cpu",
            )
            for task, sel in self.selected.items()
        }
        face_model = (config or {}).get("face_model", "data/models/face_landmarker.task")
        running = vision.RunningMode.VIDEO if mode == "video" else vision.RunningMode.IMAGE
        self.landmarker = vision.FaceLandmarker.create_from_options(
            vision.FaceLandmarkerOptions(
                base_options=python.BaseOptions(model_asset_path=str(project / face_model)),
                running_mode=running,
                num_faces=2,
                output_facial_transformation_matrixes=True,
            )
        )
        self.tracker = ObjectTracker(project)

    def faces(self, rgb, t_ms):
        image = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
        if self.mode == "video":
            self.last_ms = max(self.last_ms + 1, t_ms)
            result = self.landmarker.detect_for_video(image, self.last_ms)
        else:
            result = self.landmarker.detect(image)
        matrices = result.facial_transformation_matrixes or []
        return [
            {"points": np.array([(p.x, p.y) for p in landmarks]), "matrix": matrix}
            for landmarks, matrix in zip(result.face_landmarks, matrices, strict=False)
        ]

    def predict(self, rgb, boxes):
        from src.demo.specialists import predict_views

        return predict_views(rgb, boxes, self.models, self.selected)

    def detect(self, bgr):
        return self.tracker.update(bgr, tracking=self.mode == "video")

    def close(self):
        self.landmarker.close()
