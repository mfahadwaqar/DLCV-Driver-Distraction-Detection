import csv
import zipfile

import cv2
import numpy as np

from src.train.ai_city_frames import LABEL_MAP, extract, label_at, read_segments, seconds


def write_video(path, seconds_long=10, fps=10):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (64, 48))
    for _ in range(seconds_long * fps):
        writer.write(np.full((48, 64, 3), 120, np.uint8))
    writer.release()


def make_dataset(tmp_path):
    labels = tmp_path / "labels"
    labels.mkdir()
    with (labels / "user_id_111.csv").open("w", newline="") as stream:
        w = csv.writer(stream)
        w.writerow(["Filename", "Camera View", "Activity Type", "Start Time", "End Time",
                    "Label (Primary)", "Appearance Block"])
        w.writerow(["Dashboard_User_id_111_5", "Dashboard", "Distracted Behavior", "00:00:01", "00:00:03", "Class 2", "None"])
        w.writerow(["Dashboard_User_id_111_5", "Dashboard", "Distracted Behavior", "00:00:04", "00:00:06", "Class 13", "None"])
        w.writerow(["Dashboard_User_id_111_5", "Dashboard", "Distracted Behavior", "00:00:07", "00:00:09", "Class 12", "None"])
        w.writerow(["Rearview_User_id_111_5", "Rearview", "Distracted Behavior", "00:00:01", "00:00:03", "Class 4", "None"])
    video = tmp_path / "v.mp4"
    write_video(video)
    archive = tmp_path / "A1_x.zip"
    with zipfile.ZipFile(archive, "w") as z:
        z.write(video, "A1_x/user_id_111/Dashboard_user_id_111_NoAudio_5.MP4")
        z.write(video, "A1_x/user_id_111/Rearview_user_id_111_NoAudio_5.MP4")
        z.write(video, "A1_x/user_id_999/Dashboard_user_id_999_NoAudio_5.MP4")  # no labels: skipped
    return archive, labels


def test_time_and_label_helpers():
    assert seconds("00:01:30") == 90
    segs = [(1.0, 3.0, 2), (4.0, 6.0, 13)]
    assert label_at(segs, 2.0) == LABEL_MAP[2] == 1
    assert label_at(segs, 5.0) is None  # yawning is excluded
    assert label_at(segs, 3.5) is None


def test_read_segments_keeps_only_dashboard_rows(tmp_path):
    _, labels = make_dataset(tmp_path)
    segments = read_segments(labels)
    assert list(segments) == [("111", "5")]
    assert len(segments[("111", "5")]) == 3


def test_extract_writes_labelled_frames_for_dashboard_only(tmp_path):
    archive, labels = make_dataset(tmp_path)
    count = extract(archive, labels, tmp_path / "out", sample_fps=1.0)
    rows = list(csv.DictReader((tmp_path / "out/manifest.csv").open()))
    assert count == len(rows) == 4  # 2 s phone + 2 s passenger at 1 fps; yawn excluded
    assert {r["label"] for r in rows} == {"1", "5"}
    assert {r["driver"] for r in rows} == {"ai/111"}
    assert all((tmp_path / "out" / r["path"]).is_file() for r in rows)
