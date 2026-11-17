"""One command: image or video in -> annotated media, events.jsonl, summary.json."""

import argparse
import json
import math
import shutil
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from src.pipeline.observe import ROOT, Pipeline, RealBackend
from src.pipeline.render import draw

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
LIMITS = [
    "Distraction classifier was trained on one camera view; uncertain labels are flagged.",
    "Head yaw is head orientation, not eye gaze.",
    "Public car-cab footage; no truck-cab validation.",
]


@dataclass
class Result:
    summary: dict
    rows: list


def _resize(frame, max_width):
    if frame.shape[1] <= max_width:
        return frame
    scale = max_width / frame.shape[1]
    size = (max_width, round(frame.shape[0] * scale))
    return cv2.resize(frame, size, interpolation=cv2.INTER_AREA)


def _head_summary(rows, head):
    labels = {}
    for row in rows:
        name = row[head]["label"]
        labels[name] = labels.get(name, 0) + 1
    return {"labels": labels, "unknown_rate": labels.get("Unknown", 0) / max(1, len(rows))}


def _alerts(events):
    open_, done = {}, []
    for e in events:
        if e["kind"] == "start":
            open_[e["head"]] = {"head": e["head"], "label": e["label"], "start": e["t"], "end": None}
            done.append(open_[e["head"]])
        elif e["head"] in open_:
            open_.pop(e["head"])["end"] = e["t"]
    return done


def _reencode(path):
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        return
    tmp = path.with_suffix(".h264.mp4")
    done = subprocess.run(
        [ffmpeg, "-y", "-loglevel", "error", "-i", str(path), "-c:v", "libx264",
         "-pix_fmt", "yuv420p", str(tmp)],
        capture_output=True,
    )
    if done.returncode == 0 and tmp.is_file():
        tmp.replace(path)


def _update_active(active, events):
    for e in events:
        if e["kind"] == "end":
            active.pop(e["head"], None)
        else:
            active[e["head"]] = e["label"]


def analyze(source, out_dir, config, backend=None, max_seconds=None, progress=None):
    source, out_dir = Path(source), Path(out_dir)
    if isinstance(config, (str, Path)):
        config = json.loads(Path(config).read_text(encoding="utf-8"))
    if out_dir.exists() and any(out_dir.iterdir()):
        raise ValueError("Use a new empty output folder; previous runs are preserved")
    is_image = source.suffix.lower() in IMAGE_SUFFIXES
    out_dir.mkdir(parents=True, exist_ok=True)
    own_backend = backend is None
    if own_backend:
        backend = RealBackend(ROOT, config, "image" if is_image else "video")
    render = config.get("write_video", True)
    pipeline = Pipeline(backend, config)
    rows, events, started = [], [], time.perf_counter()
    fps, fps_assumed, annotated = None, False, None
    try:
        if is_image:
            frame = cv2.imread(str(source))
            if frame is None:
                raise ValueError(f"Cannot read image: {source}")
            frame = _resize(frame, config["max_width"])
            obs = pipeline.step(frame, 0.0)
            rows.append(obs)
            events += obs["events"]
            active = {}
            _update_active(active, obs["events"])
            events += pipeline.close(0.0)
            draw(frame, obs, active)
            annotated = out_dir / "annotated.jpg"
            cv2.imwrite(str(annotated), frame)
            if progress:
                progress(1.0)
        else:
            cap = cv2.VideoCapture(str(source))
            if not cap.isOpened():
                cap.release()
                raise ValueError(f"Cannot open video: {source}")
            fps = cap.get(cv2.CAP_PROP_FPS)
            if not math.isfinite(fps) or not 1 <= fps <= 240:
                fps, fps_assumed = config["fallback_fps"], True
            stride = max(1, round(fps / config["inference_fps"]))
            limit = math.ceil(max_seconds * fps) if max_seconds else None
            total_frames = cap.get(cv2.CAP_PROP_FRAME_COUNT)
            total = min(total_frames, limit) if limit and total_frames > 0 else (limit or total_frames)
            active, index, last_obs, last_t, writer = {}, 0, None, 0.0, None
            annotated = out_dir / "annotated.mp4" if render else None
            try:
                while limit is None or index < limit:
                    ok, frame = cap.read()
                    if not ok:
                        break
                    frame = _resize(frame, config["max_width"])
                    t = index / fps
                    if index % stride == 0:
                        last_obs = pipeline.step(frame, t)
                        rows.append(last_obs)
                        events += last_obs["events"]
                        _update_active(active, last_obs["events"])
                        last_t = t
                        if progress and total and total > 0:
                            progress(min(1.0, (index + 1) / total))
                    if not render:
                        index += 1
                        continue
                    draw(frame, last_obs, active)
                    if writer is None:
                        writer = cv2.VideoWriter(
                            str(annotated),
                            cv2.VideoWriter_fourcc(*"mp4v"),
                            fps,
                            (frame.shape[1], frame.shape[0]),
                        )
                    writer.write(frame)
                    index += 1
            finally:
                cap.release()  # also on errors, so no handle or half-written file stays open
                if writer is not None:
                    writer.release()
            if not rows:
                raise ValueError("No frames decoded from video")
            events += pipeline.close(last_t)
            if progress:
                progress(1.0)
            if render:
                _reencode(annotated)
    finally:
        if own_backend:
            backend.close()
    latency = np.array([r["latency_ms"] for r in rows])
    summary = {
        "source": str(source),
        "kind": "image" if is_image else "video",
        "samples": len(rows),
        "fps": fps,
        "fps_assumed": fps_assumed,
        "faces_seen_max": max(r["faces"] for r in rows),
        "heads": {h: _head_summary(rows, h) for h in ("distraction", "drowsiness")},
        "alerts": _alerts(events),
        "latency_ms": {
            "p50": float(np.percentile(latency, 50)),
            "p95": float(np.percentile(latency, 95)),
        },
        "wall_seconds": time.perf_counter() - started,
        "annotated": annotated.name if annotated else None,
        "limits": LIMITS,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    with (out_dir / "events.jsonl").open("w") as log:
        for e in events:
            log.write(json.dumps(e) + "\n")
    with (out_dir / "predictions.jsonl").open("w") as log:
        for r in rows:
            slim = {k: v for k, v in r.items() if k not in ("boxes", "objects")}
            log.write(json.dumps(slim, default=float) + "\n")
    return Result(summary, rows)


def main():
    parser = argparse.ArgumentParser(description="Driver monitoring: image/video -> alerts")
    parser.add_argument("--source", required=True)
    parser.add_argument("--out")
    parser.add_argument("--config", default=str(ROOT / "configs/final_pipeline.json"))
    parser.add_argument("--max-seconds", type=float)
    parser.add_argument(
        "--distraction-model",
        default="dmd",
        help="dmd = fine-tuned for the frontal dashcam (default); original = State Farm ResNet18; or a folder",
    )
    args = parser.parse_args()
    config = json.loads(Path(args.config).read_text(encoding="utf-8"))
    if args.distraction_model == "original":
        config.pop("distraction_model_dir", None)
    elif args.distraction_model != "dmd":
        config["distraction_model_dir"] = args.distraction_model
    stamp = time.strftime("%H%M%S")
    out = args.out or ROOT / "results/final_runs" / f"{Path(args.source).stem}-{stamp}"
    result = analyze(args.source, out, config, max_seconds=args.max_seconds)
    s = result.summary
    print(f"Wrote {out}")
    for head, info in s["heads"].items():
        print(f"{head}: {info['labels']}")
    for a in s["alerts"]:
        print(f"ALERT {a['head']}: {a['label']} {a['start']:.1f}s -> {a['end']}")
    lat = s["latency_ms"]
    print(f"latency p50 {lat['p50']:.0f} ms / p95 {lat['p95']:.0f} ms per sample")


if __name__ == "__main__":
    main()
