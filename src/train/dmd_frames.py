"""Extract labelled DMD action frames (224x224, same squash as the classifier input).

python -m src.train.dmd_frames --view face --sample-fps 3
Writes data/dmd_frames/<view>/<driver>/<session>_<frame>.jpg and manifest.csv with
columns: path, driver, session, t, label (project class id).
"""

import argparse
import csv
from pathlib import Path

import cv2

from src.eval.dmd_events import DMD_FPS, DMD_SPLIT, frame_labels, load_intervals
from src.eval.dmd_run import discover

ROOT = Path(__file__).resolve().parents[2]
NAME_TO_ID = {
    "Safe driving": 0,
    "Cell Phone Usage": 1,
    "Eating or drinking": 2,
    "Other object": 3,
    "Talking to passenger": 5,
}


def extract(view, sample_fps, size, out_root):
    out_root = Path(out_root) / view
    rows = []
    for split in DMD_SPLIT:
        for rec in discover(split, distraction_view=view):
            if rec.kind != "distraction":
                continue
            intervals = load_intervals(rec.annotation)
            cap = cv2.VideoCapture(str(rec.video))
            fps = cap.get(cv2.CAP_PROP_FPS) or DMD_FPS
            stride = max(1, round(fps / sample_fps))
            folder = out_root / rec.driver.replace("/", "-")
            folder.mkdir(parents=True, exist_ok=True)
            index = kept = 0
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                if index % stride == 0:
                    name = frame_labels(intervals, [index / fps], "action")[0]
                    if name in NAME_TO_ID:
                        path = folder / f"{rec.session}_{index:06d}.jpg"
                        small = cv2.resize(frame, (size, size), interpolation=cv2.INTER_AREA)
                        cv2.imwrite(str(path), small, [cv2.IMWRITE_JPEG_QUALITY, 90])
                        rows.append(
                            [
                                path.relative_to(out_root).as_posix(),
                                rec.driver,
                                rec.session,
                                f"{index / fps:.3f}",
                                NAME_TO_ID[name],
                            ]
                        )
                        kept += 1
                index += 1
            cap.release()
            print(rec.key, kept, flush=True)
    with (out_root / "manifest.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["path", "driver", "session", "t", "label"])
        writer.writerows(rows)
    return len(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--view", choices=["face", "body"], default="face")
    parser.add_argument("--sample-fps", type=float, default=3.0)
    parser.add_argument("--size", type=int, default=224)
    parser.add_argument("--out", default=str(ROOT / "data/dmd_frames"))
    args = parser.parse_args()
    print("frames:", extract(args.view, args.sample_fps, args.size, args.out))


if __name__ == "__main__":
    main()
