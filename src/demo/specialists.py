"""Current specialists on development video: correct views, boxes and review logs."""

import argparse
import csv
import json
import math
import shutil
import subprocess
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml

from src.data.yawdd import square_face_box
from src.demo.run import Classifier, Persistence, eye_bounds
from src.eval.frozen_distraction import read_json, sha256, within

TASKS = {
    "distraction": ("label_distraction", [0, 1, 2, 3, 5]),
    "eye_state": ("label_drowsiness", [0, 1]),
    "yawning": ("label_yawning", [0, 1]),
}
CLASS_NAMES = {
    "distraction": {
        0: "Safe driving",
        1: "Mobile phone use",
        2: "Eating or drinking",
        3: "Other object",
        5: "Talking to passenger",
    },
    "eye_state": {0: "Open eye", 1: "Closed/blinking"},
    "yawning": {0: "No yawn", 1: "Yawn"},
}
LIMITS = [
    "Development review, not measured video accuracy or final test evaluation.",
    "Image benchmark scores do not establish performance on this camera/video.",
    "Eye cutoff is frozen from RT-BENE validation; in-car crop transfer is unvalidated.",
    "Persistence defaults are not a validated false-alert operating point.",
    "One visible face is assumed to be the driver; multiple faces are ambiguous.",
    "Landmark boxes update at inference samples; no object detector or persistent person IDs yet.",
    "Gaze, nodding and overall Alert are unsupported. "
    "Passenger-action predictions do not prove a passenger.",
]


def inspect(project, source):
    project = Path(project).resolve()
    code_root = Path(__file__).resolve().parents[2]
    source = Path(source)
    source = (project / source).resolve() if not source.is_absolute() else source.resolve()
    if not source.is_relative_to(project / "data/demo"):
        raise ValueError("Use development footage in data/demo; keep DMD/test footage held out")
    if not source.is_file():
        raise FileNotFoundError(source)
    selections = {}
    for task, (target, ids) in TASKS.items():
        selected = read_json(project / f"configs/selected_{task}_checkpoint.json")
        folder = within(project, selected["model_dir"])
        if sha256(folder / "best.pt") != selected["checkpoint_sha256"]:
            raise ValueError(f"{task}: selected checkpoint changed")
        config = yaml.safe_load((folder / "config.yaml").read_text())
        if (
            config["label_key"] != target
            or config["class_ids"] != ids
            or any(config[k] != selected[k] for k in ("model", "image_size"))
        ):
            raise ValueError(f"{task}: selected task/configuration differs")
        if task == "eye_state":
            threshold = selected.get("decision_threshold")
            if not isinstance(threshold, (int, float)) or not 0 < threshold < 1:
                raise ValueError("Selected eye cutoff is missing")
            proposal = within(project, selected["threshold_proposal"])
            if sha256(proposal) != selected["threshold_proposal_sha256"]:
                raise ValueError("Frozen eye cutoff proposal changed")
            point = read_json(proposal)
            if (
                point["threshold"] != threshold
                or point["checkpoint_sha256"] != selected["checkpoint_sha256"]
            ):
                raise ValueError("Frozen cutoff differs from selected eye model")
        selections[task] = selected | {"folder": str(folder)}
    face = project / "data/models/face_landmarker.task"
    expected_face = read_json(project / "configs/video_demo.json")["face_model_sha256"]
    if sha256(face) != expected_face:
        raise ValueError("Official face landmark asset changed")
    is_image = source.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
    if is_image:
        frame = cv2.imread(str(source))
        if frame is None:
            raise ValueError("Cannot read image")
        size, fps, frames = [frame.shape[1], frame.shape[0]], None, 1
    else:
        cap = cv2.VideoCapture(str(source))
        try:
            if not cap.isOpened():
                raise ValueError("Cannot open video")
            fps, frames = cap.get(cv2.CAP_PROP_FPS), cap.get(cv2.CAP_PROP_FRAME_COUNT)
            size = [int(cap.get(k)) for k in (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT)]
            if not all(math.isfinite(v) and v > 0 for v in [fps, frames, *size]):
                raise ValueError("Video needs valid FPS, dimensions and frame count")
        finally:
            cap.release()
    ffmpeg = shutil.which("ffmpeg")
    if not is_image and ffmpeg is None:
        raise FileNotFoundError("FFmpeg is needed for the playable video preview")
    return {
        "ready": True,
        "kind": "image" if is_image else "video",
        "source": str(source),
        "source_sha256": sha256(source),
        "fps": fps,
        "frames": int(frames),
        "dimensions": size,
        "selected": selections,
        "face_model": str(face),
        "face_model_sha256": expected_face,
        "ffmpeg": ffmpeg,
        "source_files_sha256": {
            name: sha256(code_root / name)
            for name in ("src/demo/run.py", "src/demo/specialists.py", "src/data/yawdd.py")
        },
        "training_performed": False,
        "view_policy": {
            "eye": "original anatomical-left eye crop; original frozen cutoff",
            "still_face_fallback": (
                "upper person region for face localization only; "
                "identity/cue view unverified; no fallback cue inference"
            ),
        },
        "limits": LIMITS,
    }


def landmark_views(points, width, height):
    points = np.asarray(points, dtype=float)
    if points.shape != (478, 2) or not np.isfinite(points).all():
        return {}
    face = square_face_box(points, width, height)  # Matches YawDD preparation's 20% square pad.
    eye = eye_bounds(points[[362, 385, 387, 263, 373, 380]] * [width, height], width, height)
    mouth = points[[78, 82, 13, 312, 308, 317, 14, 87]] * [width, height]
    low, high = mouth.min(0), mouth.max(0)
    mouth_box = (
        max(0, int(low[0]) - 5),
        max(0, int(low[1]) - 5),
        min(width, int(high[0]) + 6),
        min(height, int(high[1]) + 6),
    )
    return {
        k: v
        for k, v in {"face": face, "eye": eye, "mouth": mouth_box}.items()
        if v is not None and v[2] > v[0] and v[3] > v[1]
    }


class FaceViews:
    def __init__(self, asset):
        import mediapipe as mp
        from mediapipe.tasks import python
        from mediapipe.tasks.python import vision

        self.mp = mp
        self.asset = asset
        self.image_detector = None
        self.detector = vision.FaceLandmarker.create_from_options(
            vision.FaceLandmarkerOptions(
                base_options=python.BaseOptions(model_asset_path=str(asset)),
                running_mode=vision.RunningMode.VIDEO,
                num_faces=2,
            )
        )

    def locate(self, rgb, timestamp_ms):
        image = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb)
        faces = self.detector.detect_for_video(image, timestamp_ms).face_landmarks
        if len(faces) != 1:
            return {}, "no_face" if not faces else "multiple_faces"
        h, w = rgb.shape[:2]
        return landmark_views([(p.x, p.y) for p in faces[0]], w, h), "single_face"

    def close(self):
        self.detector.close()
        if self.image_detector is not None:
            self.image_detector.close()

    def locate_person_roi(self, rgb, objects):
        """Retry an undetected still-image face in a model-proposed upper-body region."""
        candidates = [obj for obj in objects if obj["name"] == "person"]
        if not candidates:
            return {}, "no_face"
        from mediapipe.tasks import python
        from mediapipe.tasks.python import vision

        if self.image_detector is None:
            self.image_detector = vision.FaceLandmarker.create_from_options(
                vision.FaceLandmarkerOptions(
                    base_options=python.BaseOptions(model_asset_path=str(self.asset)),
                    running_mode=vision.RunningMode.IMAGE,
                    num_faces=2,
                )
            )
        height, width = rgb.shape[:2]
        x1, y1, x2, y2 = person_face_region(candidates, width, height)
        crop = np.ascontiguousarray(rgb[y1:y2, x1:x2])
        faces = self.image_detector.detect(
            self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=crop)
        ).face_landmarks
        if len(faces) != 1:
            return {}, "no_face" if not faces else "multiple_faces"
        points = [
            ((p.x * (x2 - x1) + x1) / width, (p.y * (y2 - y1) + y1) / height) for p in faces[0]
        ]
        face = landmark_views(points, width, height).get("face")
        return ({"face": face} if face else {}), "person_roi_face_only_unverified_view"


def person_face_region(candidates, width, height):
    x1, y1, x2, y2 = max(candidates, key=lambda obj: obj["confidence"])["box"]
    bottom = y1 + (y2 - y1) * 0.6
    return max(0, x1 - 15), max(0, y1 - 15), min(width, x2 + 15), min(height, int(bottom) + 15)


def decide(task, probabilities, selected):
    if probabilities is None:
        return {"label": None, "name": "Unknown", "probabilities": None, "confidence": None}
    values = np.asarray(probabilities)
    ids = TASKS[task][1]
    if (
        values.shape != (len(ids),)
        or not np.isfinite(values).all()
        or (values < 0).any()
        or (values > 1).any()
        or abs(values.sum() - 1) > 1e-5
    ):
        raise ValueError("Invalid classifier probabilities")
    index = (
        int(values[1] > selected["decision_threshold"])
        if task == "eye_state"
        else int(values.argmax())
    )
    label = ids[index]
    return {
        "label": label,
        "name": CLASS_NAMES[task][label],
        "probabilities": values.tolist(),
        "confidence": float(values[index]),
    }


def predict_views(rgb, boxes, models, selected):
    predictions = {}
    for task in TASKS:
        box_key = {"eye_state": "eye", "yawning": "face"}.get(task)
        if box_key and box_key not in boxes:
            probabilities = None
        else:
            if box_key:
                x1, y1, x2, y2 = boxes[box_key]
                image = rgb[y1:y2, x1:x2]
            else:
                image = rgb
            probabilities = models[task].probabilities(image)
        predictions[task] = decide(task, probabilities, selected[task])
    return predictions


def overlay(frame, boxes, predictions, active):
    for name, box in boxes.items():
        x1, y1, x2, y2 = box
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 220, 0), 2)
        cv2.putText(
            frame, name, (x1, max(15, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 220, 0), 1
        )
    panel = frame.copy()
    cv2.rectangle(panel, (0, 0), (frame.shape[1], min(118, frame.shape[0])), (0, 0, 0), -1)
    cv2.addWeighted(panel, 0.7, frame, 0.3, 0, frame)
    for n, task in enumerate(TASKS):
        text = f"{task} prediction: {predictions[task]['name']}"
        text += " | sustained cue: " + (
            "not assessed" if active is None else str(active[task] is not None)
        )
        cv2.putText(
            frame, text, (8, 23 + n * 26), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1
        )
    cv2.putText(
        frame,
        "DEVELOPMENT REVIEW | gaze/nod unsupported",
        (8, 106),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.4,
        (0, 220, 255),
        1,
    )
    if predictions["yawning"]["label"] == 1:
        text = "YAWN DETECTED"
        if active is not None and active.get("yawning") is not None:
            text = "SUSTAINED YAWN"
        scale = 0.75
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)
        x, y = max(4, frame.shape[1] - tw - 12), frame.shape[0] - 18
        cv2.rectangle(
            frame,
            (x - 4, max(0, y - th - 8)),
            (min(frame.shape[1], x + tw + 5), y + 7),
            (0, 80, 180),
            -1,
        )
        cv2.putText(frame, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 2)


def review_image(project, plan, output, object_detector=None):
    began = time.perf_counter()
    torch.set_num_threads(2)
    models = {t: Classifier(s["folder"], TASKS[t][0], "cpu") for t, s in plan["selected"].items()}
    detector = FaceViews(plan["face_model"])
    try:
        frame = cv2.imread(plan["source"])
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        tick = time.perf_counter()
        objects = object_detector.update(frame, tracking=False) if object_detector else []
        boxes, status = detector.locate(rgb, 0)
        classification_boxes = dict(boxes)
        if status == "no_face" and objects:
            boxes, status = detector.locate_person_roi(rgb, objects)
        predictions = predict_views(rgb, classification_boxes, models, plan["selected"])
        inference_ms = (time.perf_counter() - tick) * 1000
    finally:
        detector.close()
    output.mkdir(parents=True, exist_ok=True)
    from src.demo.workflow import record_development_usage

    record_development_usage(project, plan)
    (output / "input_provenance.json").write_text(json.dumps(plan, indent=2))
    (output / "predictions.json").write_text(
        json.dumps(
            {
                "face_status": status,
                "boxes": boxes,
                "classification_boxes": classification_boxes,
                "predictions": predictions,
                "objects": objects,
            },
            indent=2,
        )
    )
    if object_detector:
        from src.demo.objects import draw_objects

        draw_objects(frame, objects)
    overlay(frame, boxes, predictions, None)
    preview = output / "annotated_preview.jpg"
    if not cv2.imwrite(str(preview), frame) or cv2.imread(str(preview)) is None:
        raise ValueError("Saved image preview failed verification")
    if sha256(Path(plan["source"])) != plan["source_sha256"]:
        raise ValueError("Source image changed during review")
    summary = {
        "complete": True,
        "kind": "image",
        "preview": str(preview),
        "face_status": status,
        "predictions": predictions,
        "inference_ms": inference_ms,
        "end_to_end_seconds": time.perf_counter() - began,
        "temporal_cues_assessed": False,
        "training_performed": False,
        "accuracy_scored": False,
        "limits": plan["limits"],
    }
    if object_detector:
        from src.demo.objects import summarize_objects

        summary["objects"] = summarize_objects([objects])
    (output / "summary.json").write_text(json.dumps(summary, indent=2))
    with (output / "review_labels.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["task", "expected_label", "notes"])
        writer.writerows([t, "", ""] for t in TASKS)
    print("SPECIALIST REVIEW COMPLETE:", preview, flush=True)
    return summary


def run_review(project, source, output, max_seconds=12.0, inference_fps=5.0, object_detector=None):
    if not math.isfinite(max_seconds) or max_seconds <= 0 or not 0 < inference_fps <= 30:
        raise ValueError("Choose positive duration and inference FPS <=30")
    project, output = Path(project).resolve(), Path(output).resolve()
    if output.exists() and any(output.iterdir()):
        raise ValueError("Use a new empty output folder; preserve previous runs")
    began = time.perf_counter()
    plan = inspect(project, source)
    if object_detector:
        if plan["kind"] == "video" and inference_fps != object_detector.inference_fps:
            raise ValueError("Tracker buffer is configured for the pinned 5 FPS sampling rate")
        plan["object_detector"] = object_detector.provenance
        plan["limits"] = [item for item in plan["limits"] if "no object detector" not in item]
        plan["limits"] += object_detector.provenance["limitations"]
    if plan["kind"] == "image":
        return review_image(project, plan, output, object_detector)
    torch.set_num_threads(2)
    models = {t: Classifier(s["folder"], TASKS[t][0], "cpu") for t, s in plan["selected"].items()}
    detector = FaceViews(plan["face_model"])
    cap = cv2.VideoCapture(plan["source"])
    if not cap.isOpened():
        cap.release()
        detector.close()
        raise ValueError("Video could not be reopened")
    output.mkdir(parents=True, exist_ok=True)
    plan.update(
        inference_fps=inference_fps,
        max_seconds=max_seconds,
        settings={
            "eye_cutoff": plan["selected"]["eye_state"]["decision_threshold"],
            "action_confidence": 0.7,
            "persistence_seconds": 1.0,
        },
    )
    (output / "input_provenance.json").write_text(json.dumps(plan, indent=2))
    from src.demo.workflow import record_development_usage

    record_development_usage(project, plan)
    gates = {t: Persistence(1.0, max(0.75, 2 / inference_fps)) for t in TASKS}
    frame_count, samples, last_bucket, last_ms = 0, 0, -1, -1
    coverage = {"face": 0, "eye": 0}
    latency, prediction_counts, alert_counts = [], {t: {} for t in TASKS}, dict.fromkeys(TASKS, 0)
    object_observations = []
    writer = None
    loop_start = time.perf_counter()
    try:
        with (
            (output / "predictions.jsonl").open("x") as log,
            (output / "events.jsonl").open("x") as events,
        ):
            while frame_count < min(plan["frames"], math.ceil(max_seconds * plan["fps"])):
                ok, frame = cap.read()
                if not ok:
                    break
                timestamp = frame_count / plan["fps"]
                bucket = math.floor(timestamp * inference_fps + 1e-8)
                if bucket != last_bucket:
                    tick = time.perf_counter()
                    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    timestamp_ms = max(last_ms + 1, int(timestamp * 1000))
                    boxes, face_status = detector.locate(rgb, timestamp_ms)
                    last_ms, last_bucket = timestamp_ms, bucket
                    predictions = predict_views(rgb, boxes, models, plan["selected"])
                    objects = (
                        object_detector.update(frame, tracking=True) if object_detector else []
                    )
                    object_observations.append(objects)
                    for task, prediction in predictions.items():
                        label = prediction["label"]
                        # Eye decision already uses its frozen cutoff; do not threshold it twice.
                        active = (
                            label
                            if label not in (None, 0)
                            and (task == "eye_state" or prediction["confidence"] >= 0.7)
                            else None
                        )
                        for event in gates[task].update(timestamp, active):
                            events.write(json.dumps({"task": task, **event}) + "\n")
                            alert_counts[task] += event["event"] == "start"
                        name = prediction["name"]
                        prediction_counts[task][name] = prediction_counts[task].get(name, 0) + 1
                    duration = 1000 * (time.perf_counter() - tick)
                    latency.append(duration)
                    samples += 1
                    for key in coverage:
                        coverage[key] += key in boxes
                    log.write(
                        json.dumps(
                            {
                                "frame": frame_count,
                                "timestamp": timestamp,
                                "face_status": face_status,
                                "boxes": boxes,
                                "predictions": predictions,
                                "objects": objects,
                                "active_cues": {t: g.active for t, g in gates.items()},
                                "inference_ms": duration,
                            }
                        )
                        + "\n"
                    )
                    if samples == 1 or samples % 25 == 0:
                        print(
                            f"Reviewed {samples} samples / {timestamp:.1f} video seconds",
                            flush=True,
                        )
                if object_detector:
                    from src.demo.objects import draw_objects

                    draw_objects(frame, objects)
                overlay(frame, boxes, predictions, {t: g.active for t, g in gates.items()})
                if writer is None:
                    writer = cv2.VideoWriter(
                        str(output / "annotated_raw.mp4"),
                        cv2.VideoWriter_fourcc(*"mp4v"),
                        plan["fps"],
                        tuple(plan["dimensions"]),
                    )
                    if not writer.isOpened():
                        raise RuntimeError("Cannot create output video")
                writer.write(frame)
                frame_count += 1
    finally:
        cap.release()
        detector.close()
        if writer is not None:
            writer.release()
    processing = time.perf_counter() - loop_start
    expected = min(plan["frames"], math.ceil(max_seconds * plan["fps"]))
    if frame_count != expected:
        raise ValueError("Video ended early; incomplete output preserved")
    preview = output / "annotated_preview.mp4"
    subprocess.run(
        [
            plan["ffmpeg"],
            "-v",
            "error",
            "-n",
            "-i",
            str(output / "annotated_raw.mp4"),
            "-an",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(preview),
        ],
        check=True,
    )
    probe = cv2.VideoCapture(str(preview))
    decoded = 0
    try:
        while probe.read()[0]:
            decoded += 1
    finally:
        probe.release()
    if decoded != frame_count:
        raise ValueError("Saved preview failed frame-count verification")
    if sha256(Path(plan["source"])) != plan["source_sha256"]:
        raise ValueError("Source video changed during review")
    summary = {
        "complete": True,
        "kind": "video",
        "preview": str(preview),
        "processed_frames": frame_count,
        "decoded_preview_frames": decoded,
        "inference_samples": samples,
        "source_seconds": frame_count / plan["fps"],
        "processing_seconds": processing,
        "end_to_end_seconds": time.perf_counter() - began,
        "video_processing_speed_ratio": (frame_count / plan["fps"]) / processing,
        "inference_ms": {
            "median": float(np.median(latency)),
            "p95": float(np.percentile(latency, 95)),
        },
        "coverage": {k: v / samples for k, v in coverage.items()},
        "prediction_counts": prediction_counts,
        "sustained_cue_starts": alert_counts,
        "training_performed": False,
        "accuracy_scored": False,
        "limits": plan["limits"],
    }
    if object_detector:
        from src.demo.objects import summarize_objects

        summary["objects"] = summarize_objects(object_observations)
    (output / "summary.json").write_text(json.dumps(summary, indent=2))
    with (output / "review_intervals.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["task", "start_seconds", "end_seconds", "expected_label", "notes"])
    print("SPECIALIST REVIEW COMPLETE:", preview, flush=True)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--project", default=Path.cwd(), type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--seconds", default=12.0, type=float)
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--objects", action="store_true", help="Add pinned YOLO/ByteTrack evidence")
    args = parser.parse_args()
    if args.check_only:
        print(json.dumps(inspect(args.project, args.source), indent=2))
    elif args.output is None:
        parser.error("--output required")
    else:
        object_detector = None
        if args.objects:
            from src.demo.objects import ObjectTracker

            object_detector = ObjectTracker(args.project)
        run_review(
            args.project, args.source, args.output, args.seconds, object_detector=object_detector
        )
