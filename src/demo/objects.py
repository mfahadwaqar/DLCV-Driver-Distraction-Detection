"""Object evidence alongside behavior predictions; never replaces classifier labels."""

import importlib.metadata
import math
import os
from pathlib import Path

import cv2

from src.eval.frozen_distraction import read_json, sha256, within


def inspect_detector(project):
    project = Path(project).resolve()
    config = read_json(project / "configs/object_detection.json")
    weights, tracker = (within(project, config[key]) for key in ("weights", "tracker"))
    if sha256(weights) != config["weights_sha256"]:
        raise ValueError("Object detector weight hash differs")
    version = importlib.metadata.version("ultralytics")
    if version != config["ultralytics_version"]:
        raise ValueError("Use the pinned Ultralytics version")
    return config | {
        "weight_path": str(weights),
        "tracker_path": str(tracker),
        "tracker_sha256": sha256(tracker),
        "source_sha256": sha256(Path(__file__)),
        "limitations": [
            "Generic COCO detector; small or occluded objects may be missed.",
            "A detected object does not establish its use by the driver.",
            "No detection does not establish absence or Safe driving.",
            "Track IDs are local to one video; identity switches remain possible.",
            "Tracking updates at 5 FPS, not at every output frame.",
            "Person detections do not establish which person is the driver.",
        ],
    }


def object_records(result, class_names, tracking):
    """Serialize only actual, valid boxes. Single images never receive track IDs."""
    boxes = result.boxes
    if boxes is None:
        return []
    coordinates = boxes.xyxy.cpu().tolist()
    classes, confidence = boxes.cls.cpu().tolist(), boxes.conf.cpu().tolist()
    ids = boxes.id.cpu().tolist() if tracking and boxes.id is not None else [None] * len(classes)
    height, width = result.orig_shape
    records = []
    for xyxy, label, score, track_id in zip(coordinates, classes, confidence, ids, strict=True):
        if not all(math.isfinite(v) for v in [*xyxy, label, score]):
            raise ValueError("Detector returned nonfinite values")
        if int(label) not in class_names or not 0 <= score <= 1:
            raise ValueError("Detector returned an unexpected class/confidence")
        x1, y1, x2, y2 = xyxy
        bounds = [
            max(0, min(width, int(x1))),
            max(0, min(height, int(y1))),
            max(0, min(width, math.ceil(x2))),
            max(0, min(height, math.ceil(y2))),
        ]
        if bounds[2] <= bounds[0] or bounds[3] <= bounds[1]:
            continue
        if track_id is not None and (not math.isfinite(track_id) or track_id < 0):
            raise ValueError("Invalid track ID")
        records.append(
            {
                "class_id": int(label),
                "name": class_names[int(label)],
                "confidence": float(score),
                "box": bounds,
                "track_id": int(track_id) if track_id is not None else None,
            }
        )
    return records


class ObjectTracker:
    def __init__(self, project):
        self.provenance = inspect_detector(project)
        self.inference_fps = self.provenance["inference_fps"]
        # Keep package-generated settings inside this workspace; avoid runtime installs.
        os.environ["YOLO_CONFIG_DIR"] = str(Path(project).resolve() / ".cache/ultralytics")
        os.environ["YOLO_AUTOINSTALL"] = "false"
        os.environ["YOLO_VERBOSE"] = "false"
        from ultralytics import YOLO, settings

        settings.update({"sync": False, "hub": False})
        self.model = YOLO(self.provenance["weight_path"], task="detect")
        self.names = {int(k): v for k, v in self.provenance["class_names"].items()}
        if any(self.model.names[k] != v for k, v in self.names.items()):
            raise ValueError("Detector taxonomy differs from pinned COCO class IDs")

    def update(self, bgr, tracking):
        config = self.provenance
        kwargs = {
            "source": bgr,
            "imgsz": config["image_size"] if tracking else config["still_image_size"],
            "conf": config["confidence"],
            "iou": config["iou"],
            "classes": config["class_ids"],
            "max_det": config["max_detections"],
            "device": config["device"],
            "save": False,
            "verbose": False,
        }
        if tracking:
            results = self.model.track(**kwargs, persist=True, tracker=config["tracker_path"])
        else:
            results = self.model.predict(**kwargs)
        if len(results) != 1:
            raise ValueError("Expected exactly one detector result per frame")
        return object_records(results[0], self.names, tracking)


def draw_objects(frame, records):
    for record in records:
        x1, y1, x2, y2 = record["box"]
        caption = f"{record['name']} {record['confidence']:.2f}"
        if record["track_id"] is not None:
            caption += f" ID {record['track_id']}"
        cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 210, 0), 2)
        label_y = y1 - 6 if y1 > 135 else min(frame.shape[0] - 8, y2 - 8)
        cv2.putText(
            frame,
            caption,
            (x1 + 3, max(15, label_y)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (255, 210, 0),
            2,
        )


def summarize_objects(observations):
    counts, track_ids = {}, {}
    for records in observations:
        for record in records:
            name = record["name"]
            counts[name] = counts.get(name, 0) + 1
            if record["track_id"] is not None:
                track_ids.setdefault(name, set()).add(record["track_id"])
    return {
        "detection_observations": counts,
        "track_ids": {k: sorted(v) for k, v in track_ids.items()},
        "accuracy_scored": False,
        "behavior_predictions_changed": False,
    }
