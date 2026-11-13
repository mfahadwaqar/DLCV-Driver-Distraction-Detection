import glob
from pathlib import Path

import pytest

from src.eval.dmd_events import (
    DMD_FPS,
    DMD_SPLIT,
    Interval,
    frame_labels,
    load_intervals,
    to_project_label,
)

ROOT = Path(__file__).resolve().parents[1]
DISTRACTION = sorted(glob.glob(str(ROOT / "data/dmd/inspection/dmd-dataset-distraction-gA-1/dmd/gA/1/s1/*.json")))
DROWSINESS = sorted(glob.glob(str(ROOT / "data/dmd/inspection/dmd-dataset-drowsiness-gA-1/dmd/gA/1/s5/*.json")))
needs_data = pytest.mark.skipif(not (DISTRACTION and DROWSINESS), reason="DMD annotations not present")


@needs_data
def test_load_intervals_reads_openlabel():
    intervals = load_intervals(DISTRACTION[0])
    assert intervals
    assert all(isinstance(i, Interval) and i.start_s < i.end_s for i in intervals)
    assert any(i.label == "driver_actions/safe_drive" for i in intervals)


@needs_data
def test_inclusive_frame_end_becomes_half_open_seconds():
    intervals = load_intervals(DROWSINESS[0])
    yawn = [i for i in intervals if i.label == "yawning/Yawning without hand"]
    first = min(yawn, key=lambda i: i.start_s)
    assert first.start_s == pytest.approx(1363 / DMD_FPS)
    assert first.end_s == pytest.approx(1561 / DMD_FPS)


def test_frame_labels_unlabelled_is_none():
    intervals = [Interval("driver_actions/drinking", 1.0, 2.0)]
    assert frame_labels(intervals, [0.5, 1.0, 1.99, 2.0], "action") == [
        "none",
        "Eating or drinking",
        "Eating or drinking",
        "none",
    ]


def test_mapping_is_explicit_and_never_silent():
    assert to_project_label("driver_actions/texting_left", "action") == "Cell Phone Usage"
    assert to_project_label("driver_actions/phonecall_right", "action") == "Cell Phone Usage"
    assert to_project_label("driver_actions/talking_to_passenger", "action") == "Talking to passenger"
    assert to_project_label("driver_actions/reach_side", "action") == "Other object"
    assert to_project_label("driver_actions/unclassified", "action") == "none"
    assert to_project_label("gaze_on_road/not_looking_road", "gaze") == "Gaze off road"
    assert to_project_label("eyes_state/close", "drowsiness") == "Eyes closed"
    assert to_project_label("yawning/Yawning with hand", "drowsiness") == "Yawning"
    assert to_project_label("talking/talking", "action") == "none"
    with pytest.raises(KeyError):
        to_project_label("driver_actions/not_a_real_label", "action")


def test_split_keeps_each_driver_in_one_partition():
    dev, test = set(DMD_SPLIT["dev"]), set(DMD_SPLIT["test"])
    assert dev and test and not dev & test
