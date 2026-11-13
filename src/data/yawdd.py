"""Prepare binary yawning supervision without inventing Alert or other labels."""

import argparse
import csv
import hashlib
import json
import math
import random
import re
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from src.data.manifest import load_manifest
from src.data.splits import assert_no_leakage, fingerprint

LABEL_SHA256 = "b5ca0bc584e5b1311d62de2f37f848bdeb1f5a5cf239a5c5e420f853465b6d66"
FACE_SHA256 = "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff"


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def mirror_subject(recording):
    match = re.match(r"Mirror/(\d+)-(Male|Female)", recording, re.IGNORECASE)
    if not match:
        raise ValueError("Initial cohort requires a provider-numbered Mirror recording")
    return f"mirror_{match[2].lower()}_{int(match[1]):03d}"


def read_labels(archive):
    labels = defaultdict(dict)
    with zipfile.ZipFile(archive) as contents:
        for item in contents.infolist():
            if item.is_dir() or not item.filename.endswith(".txt"):
                continue
            recording, filename = item.filename.rsplit("/labels/", 1)
            if not recording.startswith("Mirror/"):
                continue
            frame = int(Path(filename).stem.rsplit("_", 1)[0])
            parts = contents.read(item).decode("utf-8").split()
            if len(parts) != 5 or parts[0] not in {"0", "1"} or frame < 0:
                raise ValueError(f"Invalid YOLO label: {item.filename}")
            target = int(parts[0])  # Filename suffix is not the classification target.
            previous = labels[recording].get(frame, target)
            labels[recording][frame] = target if previous == target else -1
    return dict(labels)


def square_face_box(points, width, height, padding=0.2):
    points = np.asarray(points, dtype=float)
    if points.ndim != 2 or points.shape[1] != 2 or not np.isfinite(points).all():
        return None
    low = points.min(axis=0) * [width, height]
    high = points.max(axis=0) * [width, height]
    side = min(min(width, height), max(high - low) * (1 + padding))
    if side < 20:
        return None
    center = (low + high) / 2
    x = int(max(0, min(width - side, center[0] - side / 2)))
    y = int(max(0, min(height - side, center[1] - side / 2)))
    side = int(math.ceil(side))
    return x, y, min(width, x + side), min(height, y + side)


class FaceCropper:
    def __init__(self, model_path):
        import mediapipe as mp
        from mediapipe.tasks import python
        from mediapipe.tasks.python import vision

        self.mp = mp
        self.detector = vision.FaceLandmarker.create_from_options(
            vision.FaceLandmarkerOptions(
                base_options=python.BaseOptions(model_asset_path=str(model_path)),
                running_mode=vision.RunningMode.IMAGE,
                num_faces=3,
            )
        )

    def box(self, rgb):
        result = self.detector.detect(
            self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb)
        )
        height, width = rgb.shape[:2]
        boxes = [
            square_face_box([(p.x, p.y) for p in face], width, height)
            for face in result.face_landmarks
        ]
        boxes = [box for box in boxes if box is not None]
        return max(boxes, key=lambda b: (b[2] - b[0]) * (b[3] - b[1])) if boxes else None

    def close(self):
        self.detector.close()


def subject_assignment(subjects, seed=42):
    subjects = sorted(set(subjects))
    if len(subjects) < 3:
        raise ValueError("At least three provider groups are required")
    random.Random(seed).shuffle(subjects)
    train = min(len(subjects) - 2, max(1, len(subjects) * 70 // 100))
    val = min(len(subjects) - train - 1, max(1, len(subjects) * 15 // 100))
    return {
        subject: "train" if i < train else "val" if i < train + val else "test"
        for i, subject in enumerate(subjects)
    }


def prepare(project, output, target_fps=2.0, image_size=224):
    project, output = Path(project).resolve(), Path(output).resolve()
    if target_fps <= 0 or image_size < 32:
        raise ValueError("Positive sample FPS and image size >=32 are required")
    annotation = project / "data/yawdd_plus/dataset.zip"
    model = project / "data/models/face_landmarker.task"
    if sha256(annotation) != LABEL_SHA256 or sha256(model) != FACE_SHA256:
        raise ValueError("Annotation release or face-model hash mismatch")
    with (project / "data/yawdd_plus/recording_video_mapping.csv").open(
        newline="", encoding="utf-8"
    ) as stream:
        mappings = [
            r for r in csv.DictReader(stream) if r["annotation_recording"].startswith("Mirror/")
        ]
    assignment = subject_assignment(mirror_subject(r["annotation_recording"]) for r in mappings)
    config = {
        "version": 1,
        "target_fps": target_fps,
        "image_size": image_size,
        "annotation_sha256": LABEL_SHA256,
        "face_model_sha256": FACE_SHA256,
        "source_archive_sha256": json.loads(
            (project / "data/yawdd/gzip_intake_report.json").read_text()
        )["source_sha256"],
        "crop": "largest detected face; landmark extent plus 20 percent square padding",
        "seed": 42,
        "subject_assignment": assignment,
        "excluded_view": "Dash: cross-view participant correspondence not established",
    }
    output.mkdir(parents=True, exist_ok=True)
    config_path = output / "preparation_config.json"
    if config_path.exists():
        if json.loads(config_path.read_text()) != config:
            raise ValueError("Existing preparation differs; use another output directory")
    elif any(output.iterdir()):
        raise ValueError("Output is nonempty and has no matching preparation record")
    else:
        config_path.write_text(json.dumps(config, indent=2) + "\n")
    records_dir = output / "records"
    records_dir.mkdir(exist_ok=True)
    labels = read_labels(annotation)
    cropper = FaceCropper(model)
    all_rows, all_failures = [], []
    try:
        for number, mapping in enumerate(mappings, 1):
            recording = mapping["annotation_recording"]
            slug = recording.replace("/", "_")
            record_file = records_dir / f"{slug}.json"
            if record_file.exists():
                record = json.loads(record_file.read_text())
                if any(not (output / r["path"]).is_file() for r in record["rows"]):
                    raise ValueError("A completed preparation record has missing crop files")
            else:
                video = project / mapping["matched_video_path"]
                if not video.resolve().is_relative_to(project / "data/yawdd/extracted"):
                    raise ValueError("Video mapping leaves the verified YawDD directory")
                cap = cv2.VideoCapture(str(video))
                if not cap.isOpened():
                    raise ValueError(f"Cannot open {video}")
                fps = cap.get(cv2.CAP_PROP_FPS)
                stride = max(1, round(fps / target_fps))
                chosen = [i for i in sorted(labels[recording]) if i % stride == 0]
                rows, failures = [], []
                for index in chosen:
                    target = labels[recording][index]
                    if target == -1:
                        continue
                    cap.set(cv2.CAP_PROP_POS_FRAMES, index)
                    ok, bgr = cap.read()
                    failure = {
                        "recording": recording,
                        "frame_index": index,
                        "subject_id": mirror_subject(recording),
                        "label_yawning": target,
                    }
                    if not ok or abs(cap.get(cv2.CAP_PROP_POS_FRAMES) - index - 1) > 0.5:
                        failures.append({**failure, "reason": "frame decode/seek failure"})
                        continue
                    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                    box = cropper.box(rgb)
                    if box is None:
                        failures.append({**failure, "reason": "no valid detected face"})
                        continue
                    x0, y0, x1, y1 = box
                    crop = Image.fromarray(rgb[y0:y1, x0:x1]).resize(
                        (image_size, image_size), Image.Resampling.BILINEAR
                    )
                    relative = Path("faces") / slug / f"{index:08d}.jpg"
                    target_path = output / relative
                    target_path.parent.mkdir(parents=True, exist_ok=True)
                    crop.save(target_path, quality=92)
                    rows.append(
                        {
                            "path": relative.as_posix(),
                            "subject_id": mirror_subject(recording),
                            "dataset": "yawdd",
                            "label_distraction": -1,
                            "label_drowsiness": -1,
                            "label_yawning": target,
                            "metadata": json.dumps(
                                {
                                    "recording": recording,
                                    "frame_index": index,
                                    "fps": fps,
                                    "face_box": box,
                                    "image_sha256": sha256(target_path),
                                },
                                sort_keys=True,
                            ),
                        }
                    )
                cap.release()
                record = {"recording": recording, "rows": rows, "failures": failures}
                temporary = record_file.with_suffix(".json.part")
                temporary.write_text(json.dumps(record))
                temporary.replace(record_file)
            all_rows.extend(record["rows"])
            all_failures.extend(record["failures"])
            if number % 10 == 0 or number == len(mappings):
                print(
                    json.dumps(
                        {
                            "recordings_done": number,
                            "recordings_total": len(mappings),
                            "face_crops": len(all_rows),
                            "failed_samples": len(all_failures),
                        }
                    ),
                    flush=True,
                )
    finally:
        cropper.close()
    with (output / "manifest.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(all_rows[0]))
        writer.writeheader()
        writer.writerows(all_rows)
    loaded = load_manifest(output / "manifest.csv")
    parts = {
        name: [r for r in loaded if assignment[r["subject_id"].split(":", 1)[1]] == name]
        for name in ("train", "val", "test")
    }
    assert_no_leakage(parts)
    for name in ("train", "val", "test"):
        if {r["label_yawning"] for r in parts[name]} != {0, 1}:
            raise ValueError(f"Both classes required in {name}; do not resplit using test scores")
    (output / "splits.json").write_text(
        json.dumps(
            {
                "seed": 42,
                "fractions": [0.7, 0.15, 0.15],
                "fingerprint": fingerprint(loaded),
                "splits": parts,
            },
            indent=2,
        )
    )
    (output / "failed_samples.json").write_text(json.dumps(all_failures, indent=2))
    report = {
        "prepared_samples": len(loaded),
        "source_recordings": len(mappings),
        "provider_groups": len(assignment),
        "sample_target_fps": target_fps,
        "image_size": image_size,
        "failed_sample_count": len(all_failures),
        "splits": {
            name: {
                "samples": len(rows),
                "subjects": len({r["subject_id"] for r in rows}),
                "labels": dict(Counter(r["label_yawning"] for r in rows)),
            }
            for name, rows in parts.items()
        },
        "manifest_sha256": sha256(output / "manifest.csv"),
        "training_ready_for": "binary yawning baseline only",
        "limitations": [
            "Metrics are conditional on face detection; failures are recorded separately",
            "No-yawn does not establish Alert, open eyes, or safe driving",
            "Dashboard recordings excluded until cross-view identities are resolved",
            "Gaze, nodding and the shared model remain separate project work",
        ],
    }
    (output / "preparation_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path.cwd())
    parser.add_argument("--output", type=Path, default=Path("data/yawdd/prepared"))
    parser.add_argument("--sample-fps", type=float, default=2.0)
    args = parser.parse_args()
    prepare(args.project, args.output, args.sample_fps)


if __name__ == "__main__":
    main()
