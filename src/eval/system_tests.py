"""System-level tests of the frozen pipeline on video.

python -m src.eval.system_tests yawdd   # T4: YawDD held-out videos, yawning frame and event scores
python -m src.eval.system_tests stress  # T5: DMD test drivers with synthetic damage
Inference only. Nothing is trained or tuned. Results go to results/testing/<test>_<stamp>/.
"""

import argparse
import csv
import json
import tempfile
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from src.eval.dmd_events import (
    combine_event_metrics,
    event_metrics,
    frame_labels,
    load_intervals,
    stream_metrics,
)
from src.eval.dmd_run import ALERTABLE, discover, offline_alerts, proposed_alerts, replay, stream_predictions

ROOT = Path(__file__).resolve().parents[2]


def load_config(fps=2.0):
    config = json.loads((ROOT / "configs/final_pipeline.json").read_text())
    config["inference_fps"] = fps
    config["write_video"] = False
    return config


def observe(video, config, backend, cache_file=None):
    """Run the pipeline (shared backend) and keep slim observations, cached on disk."""
    from src.pipeline.cli import analyze

    if cache_file and Path(cache_file).is_file():
        return json.loads(Path(cache_file).read_text())
    with tempfile.TemporaryDirectory() as tmp:
        result = analyze(video, Path(tmp) / "run", config, backend=backend)
    rows = [{k: v for k, v in r.items() if k != "boxes"} for r in result.rows]
    if cache_file:
        Path(cache_file).parent.mkdir(parents=True, exist_ok=True)
        Path(cache_file).write_text(json.dumps(rows, default=float))
    return rows


# ----------------------------------------------------------------------------- T4: YawDD


def yawdd_recordings():
    splits = json.loads((ROOT / "data/yawdd/prepared/splits.json").read_text())["splits"]["test"]
    mapping = {}
    with (ROOT / "data/yawdd_plus/recording_video_mapping.csv").open(newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            mapping[r["annotation_recording"]] = ROOT / r["matched_video_path"].replace("\\", "/")
    out = defaultdict(lambda: {"gt": {}, "fps": None, "group": None})
    for row in splits:
        rec = row["metadata"]["recording"]
        out[rec]["gt"][row["metadata"]["frame_index"]] = int(row["label_yawning"])
        out[rec]["fps"] = row["metadata"]["fps"]
        out[rec]["group"] = row["subject_id"]
    for rec, info in out.items():
        info["video"] = mapping[rec]
        assert info["video"].is_file(), info["video"]
    return dict(out)


def gt_intervals(gt, fps, gap_frames=30, step_frames=15):
    """Contiguous runs of yawn-labelled sampled frames -> [("Yawning", start_s, end_s)]."""
    frames = sorted(i for i, v in gt.items() if v == 1)
    runs, current = [], []
    for i in frames:
        if current and i - current[-1] > gap_frames:
            runs.append(current)
            current = []
        current.append(i)
    if current:
        runs.append(current)
    return [("Yawning", r[0] / fps, (r[-1] + step_frames) / fps) for r in runs]


def yawn_predictions(rows, method, config):
    out = []
    for r in rows:
        if method == "b1":
            out.append("Unknown" if r["rules_state"] is None else ("Yawn" if r["rules_state"] == 2 else "No yawn"))
        elif method == "cnn":
            y = r["predictions"]["yawning"]
            out.append(
                "Unknown" if y["label"] is None or r["faces"] == 0
                else ("Yawn" if y["label"] == 1 and y["confidence"] >= config["yawn_min_confidence"] else "No yawn")
            )
        else:
            lab = r["drowsiness"]["label"]
            out.append("Unknown" if lab == "Unknown" else ("Yawn" if lab == "Yawning" else "No yawn"))
    return out


def run_yawdd(out_dir, fps=2.0, config=None, quiet=False):
    from src.pipeline.observe import RealBackend

    config = config or load_config(fps)
    recordings = yawdd_recordings()
    cache = ROOT / "results/final_eval/cache/yawdd_test_2fps"
    cached = all((cache / f"{rec.replace('/', '_')}.json").is_file() for rec in recordings)
    backend = None if cached else RealBackend(ROOT, config, "video")  # models only if needed
    methods = ("b1", "cnn", "proposed")
    pooled = {m: {"gt": [], "pred": [], "events": []} for m in methods}
    per_group = defaultdict(lambda: {m: {"gt": [], "pred": []} for m in methods})
    try:
        for n, (rec, info) in enumerate(sorted(recordings.items()), 1):
            key = rec.replace("/", "_")
            rows = replay(observe(info["video"], config, backend, cache / f"{key}.json"), config)
            fps_video = info["fps"]
            idx = [round(r["t"] * fps_video) for r in rows]
            keep = [i for i, k in enumerate(idx) if k in info["gt"]]
            gt = ["Yawn" if info["gt"][idx[i]] == 1 else "No yawn" for i in keep]
            intervals = gt_intervals(info["gt"], fps_video)
            times = [r["t"] for r in rows]
            for m in methods:
                pred_all = yawn_predictions(rows, m, config)
                pred = [pred_all[i] for i in keep]
                pooled[m]["gt"] += gt
                pooled[m]["pred"] += pred
                per_group[info["group"]][m]["gt"] += gt
                per_group[info["group"]][m]["pred"] += pred
                if m == "proposed":
                    alerts = [a for a in proposed_alerts(rows, "drowsiness", False) if a["label"] == "Yawning"]
                else:
                    labels = ["Yawning" if p == "Yawn" else "Alert" for p in pred_all]
                    alerts = [a for a in offline_alerts(times, labels, config["alerts"]["drowsiness"]) if a["label"] == "Yawning"]
                pooled[m]["events"].append(event_metrics(alerts, intervals, times[-1] if times else 0.0, min_interval_s=1.0))
            print(f"  {n}/{len(recordings)} {rec}", flush=True)
    finally:
        if backend is not None:
            backend.close()
    report = {"test": "T4 YawDD held-out videos", "recordings": len(recordings), "methods": {}}
    for m in methods:
        f = stream_metrics(pooled[m]["gt"], pooled[m]["pred"])
        report["methods"][m] = {
            "frames": {k: f[k] for k in ("n", "scored", "unknown_rate", "accuracy", "macro_f1", "per_class_f1")},
            "events": combine_event_metrics(pooled[m]["events"]),
            "yawn_f1_by_group": {
                g: stream_metrics(v[m]["gt"], v[m]["pred"])["per_class_f1"].get("Yawn")
                for g, v in sorted(per_group.items())
            },
        }
    return write_report(out_dir, report)


# ----------------------------------------------------------------------------- T5: stress


def _dark(f):
    return (f.astype(np.float32) * 0.25).clip(0, 255).astype(np.uint8)


def _noise(f):
    rng = np.random.default_rng(0)
    return (f.astype(np.float32) + rng.normal(0, 25, f.shape)).clip(0, 255).astype(np.uint8)


def _lowres(f):
    h, w = f.shape[:2]
    return cv2.resize(cv2.resize(f, (w // 5, h // 5), interpolation=cv2.INTER_AREA), (w, h))


def _occluded(f):
    g = f.copy()
    h, w = g.shape[:2]
    g[int(0.15 * h) : int(0.85 * h), int(0.25 * w) : int(0.75 * w)] = 0
    return g


def _gray(f):
    return cv2.cvtColor(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)


CONDITIONS = {
    "clean (re-encoded)": lambda f: f,
    "dark (25% brightness)": _dark,
    "blur": lambda f: cv2.GaussianBlur(f, (0, 0), 6),
    "low resolution (1/5)": _lowres,
    "noise": _noise,
    "grayscale (infrared-like)": _gray,
    "face covered": _occluded,
    "rotated 90 degrees": lambda f: cv2.rotate(f, cv2.ROTATE_90_CLOCKWISE),
}


def perturbed_video(source, transform, target):
    cap = cv2.VideoCapture(str(source))
    fps = cap.get(cv2.CAP_PROP_FPS)
    writer = None
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = transform(cv2.resize(frame, (960, 540)))
        if writer is None:
            writer = cv2.VideoWriter(str(target), cv2.VideoWriter_fourcc(*"mp4v"), fps, (frame.shape[1], frame.shape[0]))
        writer.write(frame)
    writer.release()
    cap.release()


def run_stress(out_dir, fps=2.0):
    from src.pipeline.observe import RealBackend

    config = load_config(fps)
    recs = [r for r in discover("test", kinds=("drowsiness",))]
    report = {"test": "T5 stress on DMD test drivers (drowsiness, frontal camera)", "conditions": {}}
    for name, transform in CONDITIONS.items():
        pooled = {m: {"gt": [], "pred": [], "events": []} for m in ("b1", "proposed")}
        unknown_alert = 0
        backend = RealBackend(ROOT, config, "video")
        try:
            for rec in recs:
                with tempfile.TemporaryDirectory() as tmp:
                    video = Path(tmp) / "v.mp4"
                    perturbed_video(rec.video, transform, video)
                    rows = replay(observe(video, config, backend), config)
                times = [r["t"] for r in rows]
                intervals = load_intervals(rec.annotation)
                gt = frame_labels(intervals, times, "drowsiness")
                mapped = []
                from src.eval.dmd_events import to_project_label

                for i in intervals:
                    label = to_project_label(i.label, "drowsiness")
                    if label in ALERTABLE["drowsiness"] and i.start_s < times[-1]:
                        mapped.append((label, i.start_s, i.end_s))
                for m in pooled:
                    pred = stream_predictions(rows, "drowsiness", m)
                    pooled[m]["gt"] += gt
                    pooled[m]["pred"] += pred
                    alerts = (
                        proposed_alerts(rows, "drowsiness", False)
                        if m == "proposed"
                        else offline_alerts(times, pred, config["alerts"]["drowsiness"])
                    )
                    alerts = [a for a in alerts if a["label"] in ALERTABLE["drowsiness"]]
                    pooled[m]["events"].append(event_metrics(alerts, mapped, times[-1]))
                unknown_alert += sum(
                    1 for r in rows if r["faces"] == 0 and r["drowsiness"]["label"] not in ("Unknown",)
                )
        finally:
            backend.close()
        report["conditions"][name] = {
            "frames_with_no_face_but_a_drowsiness_label": unknown_alert,
            **{
                m: {
                    "macro_f1": (f := stream_metrics(pooled[m]["gt"], pooled[m]["pred"]))["macro_f1"],
                    "unknown_rate": f["unknown_rate"],
                    "accuracy": f["accuracy"],
                    "event_recall": (e := combine_event_metrics(pooled[m]["events"]))["event_recall"],
                    "false_alerts_per_hour": e["false_alerts_per_hour"],
                }
                for m in pooled
            },
        }
        print("  done", name, flush=True)
    return write_report(out_dir, report)


# ----------------------------------------------------------------------------- output


def _f(v, spec=".3f"):
    return "n/a" if v is None else format(v, spec)


def write_report(out_dir, report, quiet=False):
    if out_dir is None:
        return report
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.json").write_text(json.dumps(report, indent=2, default=float))
    lines = [f"## {report['test']}", ""]
    if "methods" in report:
        lines += [f"{report['recordings']} held-out recordings.", "",
                  "| Method | Yawn F1 | Yawn precision | Yawn recall | Macro-F1 | Unknown | Event recall | Median time to alert (s) | False alerts/h |",
                  "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
        for m, v in report["methods"].items():
            f, e = v["frames"], v["events"]
            lines.append(
                f"| {m} | {_f(f['per_class_f1'].get('Yawn'))} | | | {_f(f['macro_f1'])} | {_f(f['unknown_rate'])} | "
                f"{_f(e['event_recall'])} | {_f(e['median_time_to_alert_s'], '.2f')} | {_f(e['false_alerts_per_hour'], '.1f')} |"
            )
    else:
        lines += ["| Condition | B1 macro-F1 | Proposed macro-F1 | Unknown rate (proposed) | Event recall (proposed) | False alerts/h (proposed) | No-face frames given a label |",
                  "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
        for name, v in report["conditions"].items():
            p = v["proposed"]
            lines.append(
                f"| {name} | {_f(v['b1']['macro_f1'])} | {_f(p['macro_f1'])} | {_f(p['unknown_rate'])} | "
                f"{_f(p['event_recall'])} | {_f(p['false_alerts_per_hour'], '.1f')} | {v['frames_with_no_face_but_a_drowsiness_label']} |"
            )
    (out / "report.md").write_text("\n".join(lines))
    print("\n".join(lines))
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("test", choices=["yawdd", "stress"])
    args = parser.parse_args()
    out = ROOT / "results/testing" / f"{'t4_yawdd' if args.test == 'yawdd' else 't5_stress'}_{time.strftime('%Y%m%d-%H%M%S')}"
    (run_yawdd if args.test == "yawdd" else run_stress)(out)


if __name__ == "__main__":
    main()
