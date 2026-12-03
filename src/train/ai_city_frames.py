"""Extract labelled dashboard-camera frames from an AI City Track 3 (A1) zip.

python -m src.train.ai_city_frames --zip data/ai_city/A1_1.zip --labels <folder with user_id_*.csv>
Only dashboard-view videos are read (the frontal camera). The videos are infrared; frames
are written as 224x224 JPEG with a manifest in the same format as src.train.dmd_frames
(path, driver, session, t, label) so src.train.dmd_finetune can read it.
Research use only: the dataset licence forbids commercial use and redistribution.
"""

import argparse
import csv
import re
import tempfile
import zipfile
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[2]
# AI City class -> project class id (0 safe, 1 phone, 2 eating/drinking, 3 other, 5 passenger).
# 13 yawning, 14 hand on head and 15 singing/dancing are ambiguous for the distraction head.
LABEL_MAP = {0: 0, 1: 2, 2: 1, 3: 1, 4: 2, 5: 1, 6: 1, 7: 3, 8: 3, 9: 3, 10: 3, 11: 5, 12: 5}
CSV_NAME = re.compile(r"Dashboard_user_id_(\d+)_(\d+)\s*$", re.IGNORECASE)
VIDEO_NAME = re.compile(r"Dashboard_user_id_(\d+)_NoAudio_(\d+)\.mp4$", re.IGNORECASE)


def seconds(text):
    h, m, s = (float(x) for x in text.strip().split(":"))
    return h * 3600 + m * 60 + s


def read_segments(labels_dir):
    """{(user, variant): [(start_s, end_s, class)]} for dashboard rows of every csv."""
    segments = {}
    for path in sorted(Path(labels_dir).rglob("user_id_*.csv")):
        with path.open(newline="", encoding="utf-8-sig") as stream:
            for row in csv.DictReader(stream):
                match = CSV_NAME.search(row["Filename"].strip().replace("User", "user"))
                if not match or row["Camera View"].strip().lower() != "dashboard":
                    continue
                label = int(re.search(r"\d+", row["Label (Primary)"]).group())
                segments.setdefault((match.group(1), match.group(2)), []).append(
                    (seconds(row["Start Time"]), seconds(row["End Time"]), label)
                )
    return segments


def label_at(segments, t):
    for start, end, label in segments:
        if start <= t < end:
            return LABEL_MAP.get(label)
    return None


def extract(zip_path, labels_dir, out_dir, sample_fps=1.0, size=224):
    segments = read_segments(labels_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    with zipfile.ZipFile(zip_path) as archive:
        for info in archive.infolist():
            match = VIDEO_NAME.search(Path(info.filename).name)
            if info.is_dir() or not match or match.groups() not in segments:
                continue
            user, variant = match.groups()
            with tempfile.TemporaryDirectory() as tmp:
                local = Path(tmp) / "video.mp4"
                with archive.open(info) as src, open(local, "wb") as dst:
                    while chunk := src.read(1 << 22):
                        dst.write(chunk)
                cap = cv2.VideoCapture(str(local))
                fps = cap.get(cv2.CAP_PROP_FPS)
                if not fps or fps <= 0:
                    cap.release()
                    continue
                stride = max(1, round(fps / sample_fps))
                folder = out_dir / f"ai_{user}"
                folder.mkdir(exist_ok=True)
                index = 0
                while True:
                    ok, frame = cap.read()
                    if not ok:
                        break
                    if index % stride == 0:
                        label = label_at(segments[(user, variant)], index / fps)
                        if label is not None:
                            path = folder / f"v{variant}_{index:06d}.jpg"
                            small = cv2.resize(frame, (size, size), interpolation=cv2.INTER_AREA)
                            cv2.imwrite(str(path), small, [cv2.IMWRITE_JPEG_QUALITY, 90])
                            rows.append(
                                [path.relative_to(out_dir).as_posix(), f"ai/{user}", f"v{variant}",
                                 f"{index / fps:.3f}", label]
                            )
                    index += 1
                cap.release()
            print("done", user, variant, flush=True)
    manifest = out_dir / "manifest.csv"
    new = not manifest.exists()
    with manifest.open("a", newline="") as stream:
        writer = csv.writer(stream)
        if new:
            writer.writerow(["path", "driver", "session", "t", "label"])
        writer.writerows(rows)
    return len(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--zip", required=True)
    parser.add_argument("--labels", required=True)
    parser.add_argument("--out", default=str(ROOT / "data/ai_city_frames"))
    parser.add_argument("--fps", type=float, default=1.0)
    args = parser.parse_args()
    print("frames written:", extract(args.zip, args.labels, args.out, args.fps))


if __name__ == "__main__":
    main()
