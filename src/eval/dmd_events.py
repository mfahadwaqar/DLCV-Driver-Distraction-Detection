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


def frame_labels(intervals, timestamps, stream):
    """Label each timestamp for one stream; "none" when no mapped interval covers it.

    Later intervals do not override earlier ones: the first mapped label wins, and
    streams are chosen so mapped labels within a stream do not overlap.
    """
    mapped = []
    for interval in intervals:
        try:
            label = to_project_label(interval.label, stream)
        except KeyError:
            continue
        if label != "none":
            mapped.append((interval.start_s, interval.end_s, label))
    out = []
    for t in timestamps:
        label = "none"
        for start, end, name in mapped:
            if start <= t < end:
                label = name
                break
        out.append(label)
    return out
