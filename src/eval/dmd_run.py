"""Run baselines and the proposed pipeline over DMD recordings and score them.

python -m src.eval.dmd_run --split dev|test [--fps 2] [--refresh]
Pipeline observations are cached per recording; decisions are replayed from the
cache so thresholds can be changed without re-running the models.
"""

import argparse
import json
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

from src.eval.dmd_events import (
    DMD_SPLIT,
    combine_event_metrics,
    event_metrics,
    frame_labels,
    load_intervals,
    stream_metrics,
    to_project_label,
)

ROOT = Path(__file__).resolve().parents[2]
B1_DROWSY = {0: "Alert", 1: "Eyes closed", 2: "Yawning", 3: "Head nodding", 4: "Alert"}
RAW_TO_PROJECT = {
    "Safe driving": "Safe driving",
    "Mobile phone use": "Cell Phone Usage",
    "Eating or drinking": "Eating or drinking",
    "Other object": "Other object",
    "Talking to passenger": "Talking to passenger",
}
ALERTABLE = {
    "action": {"Cell Phone Usage", "Eating or drinking", "Talking to passenger"},  # Other object is shown, never alerted
    "drowsiness": {"Eyes closed", "Yawning"},
    "gaze": {"Gaze off road"},
}
STREAM_KIND = {"drowsiness": "drowsiness", "action": "distraction", "gaze": "distraction"}
METHODS = {"drowsiness": ["b1", "proposed"], "action": ["b2", "proposed"], "gaze": ["b1"]}


@dataclass(frozen=True)
class Recording:
    kind: str
    driver: str
    session: str
    video: Path
    annotation: Path
    view: str = "face"

    @property
    def key(self):
        return f"{self.kind}_{self.view}_{self.driver.replace('/', '-')}_{self.session}"


def discover(split, root=ROOT, distraction_view="face", drivers=None, kinds=("drowsiness", "distraction")):
    root = Path(root)
    found = []
    for driver in drivers or DMD_SPLIT[split]:
        group, subject = driver.split("/")
        for kind in kinds:
            base = root / "data/dmd/prepared" / kind / "dmd" / group / subject
            for video in sorted(base.glob("s*/*.mp4")):
                view = "body" if video.name.endswith("_rgb_body.mp4") else "face"
                if view != (distraction_view if kind == "distraction" else "face"):
                    continue
                session = video.parent.name
                notes_dir = root / f"data/dmd/inspection/dmd-dataset-{kind}-{group}-{subject}/dmd"
                notes = list(notes_dir.glob(f"{group}/{subject}/{session}/*_ann_{kind}.json"))
                if notes:
                    found.append(Recording(kind, driver, session, video, notes[0], view))
    return found


def stream_predictions(rows, stream, method):
    if stream == "drowsiness":
        if method == "b1":
            return [
                "Unknown" if r["rules_state"] is None else B1_DROWSY[r["rules_state"]] for r in rows
            ]
        return [r["drowsiness"]["label"] for r in rows]
    if stream == "action":
        if method == "b2":
            return [
                "Unknown"
                if r["faces"] == 0 and not r["objects"]
                else RAW_TO_PROJECT[r["distraction"]["raw"]]
                for r in rows
            ]
        # Action ground truth has no gaze class: score the action label without head-turn override.
        return [r.get("action", r["distraction"])["label"] for r in rows]
    if stream == "gaze":
        return [
            "Unknown"
            if r["rules_state"] is None
            else ("Gaze off road" if r["rules_state"] == 4 else "On road")
            for r in rows
        ]
    raise KeyError(stream)


def offline_alerts(times, labels, alert_cfg):
    from src.pipeline.alerts import AlertTracker

    tracker, alerts, current = AlertTracker(**alert_cfg), [], None
    for t, label in zip(times, labels, strict=True):
        for e in tracker.update(t, label, 1.0):
            if e.kind == "start":
                current = {"label": e.label, "start": e.t, "end": None}
                alerts.append(current)
            elif current is not None:
                current["end"] = e.t
    for e in tracker.close(times[-1] if times else 0.0):
        if current is not None:
            current["end"] = e.t
    return alerts


def proposed_alerts(rows, head, gaze):
    current, alerts = None, []
    for r in rows:
        for e in r["events"]:
            if e["head"] != head or (e["label"] == "Gaze off road") != gaze:
                continue
            if e["kind"] == "start":
                current = {"label": e["label"], "start": e["t"], "end": None}
                alerts.append(current)
            elif current is not None and current["end"] is None:
                current["end"] = e["t"]
    return alerts


def replay(rows, config):
    """Re-run decision logic on stored observations with the given thresholds."""
    from src.pipeline.observe import Pipeline

    pipeline = Pipeline(None, config)
    out = []
    for row in rows:
        values = {k: row[k] for k in ("ear", "mar", "pitch", "yaw")}
        decided = pipeline.decide(
            row["t"], row["faces"] > 0, values, row["predictions"], row["objects"]
        )
        out.append({**row, **decided})
    if rows:
        closing = pipeline.close(rows[-1]["t"])
        out[-1]["events"] = out[-1]["events"] + closing
    return out


def load_rows(rec, config, cache_dir, max_seconds=None, refresh=False, require_cache=False):
    from src.pipeline.cli import analyze

    cache = Path(cache_dir) / f"{rec.key}.json"
    if cache.is_file() and not refresh:
        return json.loads(cache.read_text())
    if require_cache:
        raise FileNotFoundError(f"Missing cached observations: {cache}")
    with tempfile.TemporaryDirectory() as tmp:
        result = analyze(
            rec.video, Path(tmp) / "run", {**config, "write_video": False}, max_seconds=max_seconds
        )
    rows = [{k: v for k, v in r.items() if k != "boxes"} for r in result.rows]
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(rows, default=float))
    return rows


def evaluate(
    split,
    config,
    cache_dir,
    max_seconds=None,
    refresh=False,
    root=ROOT,
    distraction_view="face",
    drivers=None,
    kinds=("drowsiness", "distraction"),
    require_cache=False,
):
    recordings = discover(split, root, distraction_view, drivers, kinds)
    buckets = {
        s: {m: {"gt": [], "pred": [], "events": []} for m in ms} for s, ms in METHODS.items()
    }
    latency, per_recording = [], []
    for rec in recordings:
        rows = replay(
            load_rows(rec, config, cache_dir, max_seconds, refresh, require_cache), config
        )
        if not rows:
            continue
        times = [r["t"] for r in rows]
        intervals = load_intervals(rec.annotation)
        duration = times[-1]
        latency += [r["latency_ms"] for r in rows]
        per_recording.append({"recording": rec.key, "samples": len(rows), "duration_s": duration})
        for stream, methods in METHODS.items():
            if STREAM_KIND[stream] != rec.kind:
                continue
            gt = frame_labels(intervals, times, stream)
            mapped = []
            for i in intervals:
                label = to_project_label(i.label, stream)
                if label in ALERTABLE[stream] and i.start_s < duration:
                    mapped.append((label, i.start_s, i.end_s))
            head = "drowsiness" if stream == "drowsiness" else "distraction"
            for method in methods:
                pred = stream_predictions(rows, stream, method)
                bucket = buckets[stream][method]
                bucket["gt"] += gt
                bucket["pred"] += pred
                if stream == "gaze":
                    continue
                if method == "proposed":
                    alerts = proposed_alerts(rows, head, False)
                else:
                    alerts = offline_alerts(times, pred, config["alerts"][head])
                alerts = [a for a in alerts if a["label"] in ALERTABLE[stream]]
                bucket["events"].append(event_metrics(alerts, mapped, duration))
    report = {
        "split": split,
        "distraction_view": distraction_view,
        "recordings": per_recording,
        "streams": {},
    }
    ordered = sorted(latency)
    if ordered:
        report["latency_ms"] = {
            "p50": ordered[len(ordered) // 2],
            "p95": ordered[int(len(ordered) * 0.95)],
        }
    for stream, methods in buckets.items():
        report["streams"][stream] = {}
        for method, bucket in methods.items():
            if not bucket["gt"]:
                continue
            report["streams"][stream][method] = {
                "frames": stream_metrics(bucket["gt"], bucket["pred"]),
                "events": combine_event_metrics(bucket["events"]) if bucket["events"] else None,
            }
    return report


def _fmt(value, spec=".3f"):
    return "n/a" if value is None else format(value, spec)


def markdown(report):
    head = "| Stream | Method | Macro-F1 | Accuracy | Unknown | Event recall | Median time to alert (s) | False alerts/h |"
    lines = [f"## DMD {report['split']} split (distraction camera: {report['distraction_view']})", "", head, "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for stream, methods in report["streams"].items():
        for method, m in methods.items():
            f, e = m["frames"], m["events"] or {}
            lines.append(
                f"| {stream} | {method} | {_fmt(f['macro_f1'])} | {_fmt(f['accuracy'])} | "
                f"{_fmt(f['unknown_rate'])} | {_fmt(e.get('event_recall'))} | "
                f"{_fmt(e.get('median_time_to_alert_s'), '.2f')} | "
                f"{_fmt(e.get('false_alerts_per_hour'), '.1f')} |"
            )
    if "latency_ms" in report:
        lat = report["latency_ms"]
        lines += ["", f"Latency per sample: p50 {lat['p50']:.0f} ms, p95 {lat['p95']:.0f} ms (CPU)."]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["dev", "test"], required=True)
    parser.add_argument("--config", default=str(ROOT / "configs/final_pipeline.json"))
    parser.add_argument("--fps", type=float, default=2.0, help="inference samples per second")
    parser.add_argument("--max-seconds", type=float)
    parser.add_argument("--drivers", nargs="+", help="override the split with these drivers")
    parser.add_argument("--kinds", nargs="+", default=["drowsiness", "distraction"])
    parser.add_argument("--distraction-model-dir", help="checkpoint folder overriding the selected model")
    parser.add_argument("--cache-tag", default="")
    parser.add_argument("--view", choices=["face", "body"], default="face", help="distraction camera")
    parser.add_argument("--refresh", action="store_true", help="re-run models, ignore cache")
    args = parser.parse_args()
    config = json.loads(Path(args.config).read_text())
    config["inference_fps"] = args.fps
    if args.distraction_model_dir:
        config["distraction_model_dir"] = args.distraction_model_dir
    tag = (f"_{args.max_seconds:g}s" if args.max_seconds else "") + f"_{args.view}{args.cache_tag}"
    cache = ROOT / "results/final_eval/cache" / f"{args.split}_{args.fps:g}fps{tag}"
    report = evaluate(
        args.split, config, cache, args.max_seconds, args.refresh,
        distraction_view=args.view, drivers=args.drivers, kinds=tuple(args.kinds),
    )
    out = ROOT / "results/final_eval"
    out.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    (out / f"{args.split}-{stamp}.json").write_text(json.dumps(report, indent=2, default=float))
    text = markdown(report)
    (out / f"{args.split}-{stamp}.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
