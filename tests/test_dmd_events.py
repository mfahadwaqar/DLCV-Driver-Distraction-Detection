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


# ---- Task 6: metrics -------------------------------------------------------
from src.eval.dmd_events import event_metrics, stream_metrics  # noqa: E402


def test_unknown_excluded_from_f1_but_reported():
    gt = ["Yawning", "Yawning", "Alert", "Alert"]
    pred = ["Yawning", "Unknown", "Alert", "Yawning"]
    m = stream_metrics(gt, pred)
    assert m["n"] == 4 and m["scored"] == 3
    assert m["unknown_rate"] == pytest.approx(0.25)
    assert m["per_class_f1"]["Yawning"] == pytest.approx(2 * 0.5 * 1.0 / 1.5)
    assert m["macro_f1"] == pytest.approx((m["per_class_f1"]["Yawning"] + m["per_class_f1"]["Alert"]) / 2)


def test_none_ground_truth_is_not_scored():
    m = stream_metrics(["none", "Alert"], ["Yawning", "Alert"])
    assert m["scored"] == 1 and m["accuracy"] == 1.0


def test_time_to_alert_computed_from_interval_start():
    gt = [("Yawning", 10.0, 16.0)]
    alerts = [{"label": "Yawning", "start": 11.5, "end": 15.0}]
    m = event_metrics(alerts, gt, duration_s=60)
    assert m["event_recall"] == 1.0
    assert m["median_time_to_alert_s"] == pytest.approx(1.5)
    assert m["false_alerts"] == 0


def test_false_alerts_per_hour_counts_outside_intervals():
    gt = [("Yawning", 10.0, 16.0)]
    alerts = [
        {"label": "Yawning", "start": 11.0, "end": 14.0},
        {"label": "Yawning", "start": 30.0, "end": 32.0},  # outside any interval
        {"label": "Cell Phone Usage", "start": 12.0, "end": 13.0},  # wrong label
    ]
    m = event_metrics(alerts, gt, duration_s=1800)  # half an hour
    assert m["false_alerts"] == 2
    assert m["false_alerts_per_hour"] == pytest.approx(4.0)


def test_short_ground_truth_intervals_not_required_for_recall():
    gt = [("Eyes closed", 5.0, 5.4), ("Eyes closed", 20.0, 23.0)]
    alerts = [{"label": "Eyes closed", "start": 21.0, "end": 22.5}]
    m = event_metrics(alerts, gt, duration_s=100, min_interval_s=1.0)
    assert m["events"] == 1 and m["event_recall"] == 1.0


def test_drowsiness_priority_yawn_over_closed_over_open():
    from src.eval.dmd_events import frame_labels as fl

    intervals = [
        Interval("eyes_state/open", 0.0, 10.0),
        Interval("eyes_state/close", 4.0, 6.0),
        Interval("yawning/Yawning with hand", 5.0, 8.0),
    ]
    assert fl(intervals, [1.0, 4.5, 5.5, 9.0], "drowsiness") == [
        "Alert",
        "Eyes closed",
        "Yawning",
        "Alert",
    ]


def test_every_label_in_the_downloaded_annotations_is_mapped():
    files = glob.glob(str(ROOT / "data/dmd/inspection/dmd-dataset-*/dmd/*/*/s*/*.json"))
    if not files:
        pytest.skip("DMD annotations not present")
    for path in files:
        streams = ["drowsiness"] if "ann_drowsiness" in path else ["action", "gaze"]
        for interval in load_intervals(path):
            for stream in streams:
                to_project_label(interval.label, stream)  # must not raise


def test_missing_cache_is_an_error_not_a_silent_rerun(tmp_path):
    from src.eval.dmd_run import Recording, load_rows

    rec = Recording("drowsiness", "gA/5", "s5", tmp_path / "v.mp4", tmp_path / "a.json")
    with pytest.raises(FileNotFoundError):
        load_rows(rec, {}, tmp_path / "cache", require_cache=True)
