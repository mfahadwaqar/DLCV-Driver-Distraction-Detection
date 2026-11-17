"""Turn pipeline rows into the numbers, tables and plots shown in the web app.

Everything here is a pure function of the observations returned by
`src.pipeline.cli.analyze`; nothing here needs ground truth.
"""

from collections import Counter

import numpy as np

DIST_NAMES = ["Safe driving", "Phone", "Eating/drinking", "Other object", "Passenger"]  # ids 0,1,2,3,5
STATE_COLORS = {
    "Safe driving": "#9bd49b", "Alert": "#9bd49b", "On road": "#9bd49b",
    "Cell Phone Usage": "#e8743b", "Eating or drinking": "#f2b134", "Other object": "#b0a8d9",
    "Talking to passenger": "#8cb8e8", "Gaze off road": "#d98cc0",
    "Eyes closed": "#d9534f", "Yawning": "#e8743b", "Head nodding": "#b0a8d9", "Unknown": "#cccccc",
}


def time_shares(rows, head):
    """Percentage of processed samples carrying each label for one head."""
    counts = Counter(r[head]["label"] for r in rows)
    total = max(1, len(rows))
    return {label: 100.0 * n / total for label, n in counts.most_common()}


def summarize(rows, alerts):
    latency = np.array([r["latency_ms"] for r in rows]) if rows else np.zeros(1)
    return {
        "samples": len(rows),
        "duration_s": rows[-1]["t"] - rows[0]["t"] if len(rows) > 1 else 0.0,
        "face_found_pct": 100.0 * sum(r["faces"] > 0 for r in rows) / max(1, len(rows)),
        "distraction_shares": time_shares(rows, "distraction"),
        "drowsiness_shares": time_shares(rows, "drowsiness"),
        "alerts_per_label": dict(Counter(a["label"] for a in alerts)),
        "latency_ms_p50": float(np.percentile(latency, 50)),
        "latency_ms_p95": float(np.percentile(latency, 95)),
    }


def alerts_table(alerts):
    out = []
    for a in alerts:
        end = a["end"]
        out.append(
            {
                "head": a["head"],
                "alert": a["label"],
                "start": round(a["start"], 2),
                "end": "still active at end" if end is None else round(end, 2),
                "duration_s": None if end is None else round(end - a["start"], 2),
            }
        )
    return out


def frame_detail(row):
    """Everything the app shows for one processed sample (scores are model probabilities)."""
    p = row["predictions"]
    d = row["distraction"]
    return {
        "t": row["t"],
        "distraction_label": d["label"],
        "distraction_score": d["confidence"],
        "distraction_is_rule": d["label"] == "Gaze off road",  # head-angle rule, not a model probability
        "reliable": d["reliable"],
        "evidence": d["evidence"],
        "raw_classifier_label": d["raw"],
        "distraction_scores": dict(zip(DIST_NAMES, p["distraction"]["probabilities"], strict=True)),
        "drowsiness_label": row["drowsiness"]["label"],
        "eye_closed_score": p["eye_state"]["probabilities"][1] if p["eye_state"]["probabilities"] else None,
        "yawn_score": p["yawning"]["probabilities"][1] if p["yawning"]["probabilities"] else None,
        "ear": row["ear"], "mar": row["mar"], "pitch": row["pitch"], "yaw": row["yaw"],
        "face_found": row["faces"] > 0,
    }


def _strip(ax, rows, head, label):
    for i, r in enumerate(rows):
        end = rows[i + 1]["t"] if i + 1 < len(rows) else r["t"] + 0.5
        ax.axvspan(r["t"], end, color=STATE_COLORS.get(r[head]["label"], "#cccccc"), lw=0)
    ax.set_yticks([])
    ax.set_ylabel(label, rotation=0, ha="right", va="center", fontsize=8)


def timeline_figure(rows, alerts, rules):
    """Labels as coloured strips, eye/mouth openness and head pose as curves, alerts shaded."""
    if not rows:
        return None
    import matplotlib.pyplot as plt

    t = [r["t"] for r in rows]
    fig, axes = plt.subplots(4, 1, figsize=(9, 6.2), sharex=True, gridspec_kw={"height_ratios": [0.7, 0.7, 1.3, 1.3]})
    _strip(axes[0], rows, "distraction", "Distraction")
    _strip(axes[1], rows, "drowsiness", "Drowsiness")

    def curve(ax, key, label, color, line=None):
        ys = [np.nan if r[key] is None else r[key] for r in rows]
        ax.plot(t, ys, color=color, lw=1.2, label=label, marker="o" if len(t) < 3 else None)
        if line is not None:
            ax.axhline(line, color=color, ls="--", lw=0.8, alpha=0.7)

    curve(axes[2], "ear", "eye openness (EAR)", "#3b7ddd", rules.get("ear"))
    curve(axes[2], "mar", "mouth openness (MAR)", "#e8743b", rules.get("mar"))
    axes[2].legend(loc="upper right", fontsize=7, ncol=2)
    curve(axes[3], "yaw", "head yaw (deg)", "#8a4fd0")
    curve(axes[3], "pitch", "head pitch (deg)", "#2a9d8f")
    axes[3].legend(loc="upper right", fontsize=7, ncol=2)
    axes[3].set_xlabel("time (s)")
    for a in alerts:
        end = a["end"] if a["end"] is not None else t[-1]
        for ax in axes:
            ax.axvspan(a["start"], max(end, a["start"] + 0.2), color="red", alpha=0.12, lw=0)
    for ax in axes:
        ax.grid(alpha=0.2)
    fig.tight_layout()
    return fig
