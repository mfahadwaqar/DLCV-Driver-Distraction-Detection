"""DMD annotation loading and mapping to the project's label sets.

DMD is the external test set. Recordings are grouped by driver so a driver is
never in both partitions: gA/1 is the development driver, gA/5 and gB/6 test.
"""

import json
from dataclasses import dataclass
from pathlib import Path

DMD_FPS = 29.76
DMD_SPLIT = {"dev": ["gA/1"], "test": ["gA/5", "gB/6"]}

_PHONE = ("phonecall_left", "phonecall_right", "texting_left", "texting_right")
_OTHER = ("radio", "hair_and_makeup", "reach_side", "reach_backseat", "change_gear")

# Raw DMD action type -> project label, per stream. "none" = unlabelled for this
# stream (excluded from scoring, never treated as a negative class).
LABEL_MAP = {
    "action": {
        "driver_actions/safe_drive": "Safe driving",
        "driver_actions/drinking": "Eating or drinking",
        "driver_actions/talking_to_passenger": "Talking to passenger",
        "driver_actions/unclassified": "none",
        "talking/talking": "none",
        **{f"driver_actions/{name}": "Cell Phone Usage" for name in _PHONE},
        **{f"driver_actions/{name}": "Other object" for name in _OTHER},
    },
    "gaze": {
        "gaze_on_road/looking_road": "On road",
        "gaze_on_road/not_looking_road": "Gaze off road",
    },
    "drowsiness": {
        "eyes_state/close": "Eyes closed",
        "eyes_state/open": "Alert",
        "eyes_state/opening": "none",
        "eyes_state/closing": "none",
        "eyes_state/undefined": "none",
        "yawning/Yawning with hand": "Yawning",
        "yawning/Yawning without hand": "Yawning",
    },
}


@dataclass(frozen=True)
class Interval:
    label: str
    start_s: float
    end_s: float


def load_intervals(annotation_path, fps=DMD_FPS):
    """Read OpenLABEL actions; inclusive frame ends become half-open seconds."""
    data = json.loads(Path(annotation_path).read_text(encoding="utf-8"))["openlabel"]
    intervals = []
    for action in data["actions"].values():
        for span in action["frame_intervals"]:
            intervals.append(
                Interval(
                    action["type"],
                    span["frame_start"] / fps,
                    (span["frame_end"] + 1) / fps,
                )
            )
    return sorted(intervals, key=lambda i: (i.start_s, i.end_s))


def to_project_label(raw, stream):
    """Map a raw DMD type; labels outside the stream map are ignored by callers
    only through frame_labels, while an unknown raw type in a mapped group fails."""
    mapping = LABEL_MAP[stream]
    if raw in mapping:
        return mapping[raw]
    group = raw.split("/")[0]
    if any(key.split("/")[0] == group for key in mapping):
        raise KeyError(f"Unmapped DMD label in {stream} stream: {raw}")
    return "none"


PRIORITY = {"drowsiness": ["Yawning", "Eyes closed", "Alert"]}


def frame_labels(intervals, timestamps, stream):
    """Label each timestamp for one stream; "none" when no mapped interval covers it.

    Where mapped intervals overlap, PRIORITY[stream] decides (yawning over closed
    eyes over open eyes); otherwise the first mapped label wins.
    """
    mapped = []
    for interval in intervals:
        try:
            label = to_project_label(interval.label, stream)
        except KeyError:
            continue
        if label != "none":
            mapped.append((interval.start_s, interval.end_s, label))
    order = PRIORITY.get(stream, [])
    out = []
    for t in timestamps:
        labels = [name for start, end, name in mapped if start <= t < end]
        if not labels:
            out.append("none")
        else:
            ranked = [name for name in order if name in labels]
            out.append(ranked[0] if ranked else labels[0])
    return out


# --------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------


def stream_metrics(gt, pred):
    """Frame-level metrics. Unlabelled ground truth (none) is not scored and
    Unknown predictions are excluded from F1 but reported as unknown_rate."""
    labelled = [(g, p) for g, p in zip(gt, pred, strict=True) if g != "none"]
    scored = [(g, p) for g, p in labelled if p != "Unknown"]
    classes = sorted({g for g, _ in scored})
    per_class, confusion = {}, {}
    for g, p in scored:
        confusion.setdefault(g, {})
        confusion[g][p] = confusion[g].get(p, 0) + 1
    for c in classes:
        tp = sum(g == c and p == c for g, p in scored)
        fp = sum(g != c and p == c for g, p in scored)
        fn = sum(g == c and p != c for g, p in scored)
        per_class[c] = 2 * tp / (2 * tp + fp + fn) if tp else 0.0
    return {
        "n": len(labelled),
        "scored": len(scored),
        "unknown_rate": 1 - len(scored) / len(labelled) if labelled else None,
        "accuracy": sum(g == p for g, p in scored) / len(scored) if scored else None,
        "macro_f1": sum(per_class.values()) / len(per_class) if per_class else None,
        "per_class_f1": per_class,
        "confusion": confusion,
    }


def _overlaps(alert, start, end):
    return alert["start"] < end and (alert["end"] if alert["end"] is not None else float("inf")) > start


def event_metrics(alerts, gt_intervals, duration_s, min_interval_s=1.0, tolerance_s=1.0):
    """Event recall and time to alert over ground-truth intervals of at least
    min_interval_s (shorter ones cannot satisfy a persistence rule); false alerts
    are alerts overlapping no same-label interval, with tolerance, per video hour."""
    long_intervals = [g for g in gt_intervals if g[2] - g[1] >= min_interval_s]
    detected, delays = 0, []
    for label, start, end in long_intervals:
        hits = [a for a in alerts if a["label"] == label and _overlaps(a, start, end)]
        if hits:
            detected += 1
            delays.append(max(0.0, min(a["start"] for a in hits) - start))
    false_alerts = sum(
        not any(
            label == a["label"] and _overlaps(a, start - tolerance_s, end + tolerance_s)
            for label, start, end in gt_intervals
        )
        for a in alerts
    )
    delays_sorted = sorted(delays)
    return {
        "events": len(long_intervals),
        "detected": detected,
        "event_recall": detected / len(long_intervals) if long_intervals else None,
        "time_to_alert_s": delays,
        "median_time_to_alert_s": delays_sorted[len(delays_sorted) // 2] if delays else None,
        "false_alerts": false_alerts,
        "duration_s": duration_s,
        "false_alerts_per_hour": false_alerts / (duration_s / 3600) if duration_s else None,
    }


def combine_event_metrics(parts):
    events = sum(p["events"] for p in parts)
    detected = sum(p["detected"] for p in parts)
    delays = sorted(d for p in parts for d in p["time_to_alert_s"])
    false_alerts = sum(p["false_alerts"] for p in parts)
    duration = sum(p["duration_s"] for p in parts)
    return {
        "events": events,
        "detected": detected,
        "event_recall": detected / events if events else None,
        "median_time_to_alert_s": delays[len(delays) // 2] if delays else None,
        "false_alerts": false_alerts,
        "duration_s": duration,
        "false_alerts_per_hour": false_alerts / (duration / 3600) if duration else None,
    }
