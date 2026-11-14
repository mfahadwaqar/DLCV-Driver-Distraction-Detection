"""Assemble the final tables from cached observations (no model is run).

python -m src.eval.final_report
Reads results/final_eval/cache/* written by src.eval.dmd_run and the frozen
configs/final_pipeline.json; writes results/final_eval/final_tables.{json,md}.
"""

import json
from pathlib import Path

from src.eval.dmd_run import ROOT, evaluate

CACHE = ROOT / "results/final_eval/cache"
ZERO = {"dev": ("dev_2fps_face", ["gA/1"]), "unseen": ("test_2fps_face", ["gA/5", "gB/6"])}
FOLDS = {
    "gA/1": ("dev", "dev_2fps_face_fold_gA-1"),
    "gA/5": ("test", "test_2fps_face_fold_gA-5"),
    "gB/6": ("test", "test_2fps_face_fold_gB-6"),
}


def row(report, stream, method):
    m = report["streams"].get(stream, {}).get(method)
    if not m:
        return None
    f, e = m["frames"], m["events"] or {}
    return {
        "macro_f1": f["macro_f1"],
        "accuracy": f["accuracy"],
        "unknown_rate": f["unknown_rate"],
        "per_class_f1": f["per_class_f1"],
        "event_recall": e.get("event_recall"),
        "median_time_to_alert_s": e.get("median_time_to_alert_s"),
        "false_alerts_per_hour": e.get("false_alerts_per_hour"),
    }


def main():
    config = json.loads((ROOT / "configs/final_pipeline.json").read_text())
    config["inference_fps"] = 2.0
    tables = {"zero_shot": {}, "folds": {}}
    for group, (cache, drivers) in ZERO.items():
        report = evaluate("dev" if group == "dev" else "test", config, CACHE / cache, drivers=drivers, require_cache=True)
        tables["zero_shot"][group] = {
            "latency_ms": report.get("latency_ms"),
            "drowsiness": {m: row(report, "drowsiness", m) for m in ("b1", "proposed")},
            "gaze": {"head_yaw_rule": row(report, "gaze", "b1")},
            "action": {m: row(report, "action", m) for m in ("b2", "proposed")},
        }
    for driver, (split, cache) in FOLDS.items():
        cfg = {**config, "distraction_model_dir": "fine-tuned"}  # decisions only; cache holds outputs
        report = evaluate(split, cfg, CACHE / cache, drivers=[driver], kinds=("distraction",), require_cache=True)
        tables["folds"][driver] = {m: row(report, "action", m) for m in ("b2", "proposed")}
    out = ROOT / "results/final_eval"
    (out / "final_tables.json").write_text(json.dumps(tables, indent=2, default=float))
    print(markdown(tables))


def f(v, spec=".3f"):
    return "n/a" if v is None else format(v, spec)


def markdown(t):
    lines = []
    for group, label in (("dev", "Dev driver gA/1 (thresholds tuned here)"), ("unseen", "Unseen drivers gA/5 + gB/6 (nothing tuned here)")):
        g = t["zero_shot"][group]
        lines += [f"### {label}", "", "| Stream | Method | Macro-F1 | Accuracy | Unknown | Event recall | Median time to alert (s) | False alerts/h |", "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
        for stream in ("drowsiness", "gaze", "action"):
            for method, r in g[stream].items():
                if r:
                    lines.append(
                        f"| {stream} | {method} | {f(r['macro_f1'])} | {f(r['accuracy'])} | {f(r['unknown_rate'])} | "
                        f"{f(r['event_recall'])} | {f(r['median_time_to_alert_s'], '.2f')} | {f(r['false_alerts_per_hour'], '.1f')} |"
                    )
        if g.get("latency_ms"):
            lines += ["", f"CPU latency per sample: p50 {g['latency_ms']['p50']:.0f} ms, p95 {g['latency_ms']['p95']:.0f} ms."]
        lines.append("")
    lines += ["### Distraction with leave-one-driver-out fine-tuned model (each driver unseen by its model)", "", "| Held-out driver | Method | Macro-F1 | Accuracy | Unknown | Event recall | False alerts/h |", "| --- | --- | ---: | ---: | ---: | ---: | ---: |"]
    means = {"b2": [], "proposed": []}
    for driver, methods in t["folds"].items():
        for method, r in methods.items():
            if r:
                means[method].append(r["macro_f1"])
                lines.append(
                    f"| {driver} | {method} | {f(r['macro_f1'])} | {f(r['accuracy'])} | {f(r['unknown_rate'])} | "
                    f"{f(r['event_recall'])} | {f(r['false_alerts_per_hour'], '.1f')} |"
                )
    for method, vals in means.items():
        if vals:
            lines.append(f"| **mean of 3** | {method} | **{sum(vals) / len(vals):.3f}** | | | | |")
    return "\n".join(lines)


if __name__ == "__main__":
    main()
