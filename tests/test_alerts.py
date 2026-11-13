import pytest

from src.pipeline.alerts import AlertTracker, Event


def feed(tracker, label, start, stop, step=0.1, confidence=0.9):
    events, t = [], start
    while t < stop - 1e-9:
        events += tracker.update(round(t, 3), label, confidence)
        t += step
    return events


def test_single_frame_blip_makes_no_event():
    tracker = AlertTracker()
    events = tracker.update(0.0, "Yawning", 0.9) + tracker.update(0.1, "Alert", 0.9)
    assert events == [] and tracker.close(0.2) == []


def test_sustained_label_starts_after_persistence():
    tracker = AlertTracker(persist_seconds=1.0)
    events = feed(tracker, "Yawning", 0.0, 1.5)
    assert events == [Event("start", "Yawning", pytest.approx(1.0))]


def test_label_change_ends_and_restarts():
    tracker = AlertTracker(persist_seconds=0.5)
    events = feed(tracker, "Yawning", 0.0, 1.0) + feed(tracker, "Eyes closed", 1.0, 2.0)
    assert [(e.kind, e.label) for e in events] == [
        ("start", "Yawning"),
        ("end", "Yawning"),
        ("start", "Eyes closed"),
    ]


def test_gap_ends_event_at_last_seen_time():
    tracker = AlertTracker(persist_seconds=0.5, max_gap_seconds=0.75)
    events = feed(tracker, "Yawning", 0.0, 1.0)
    events += tracker.update(3.0, "Yawning", 0.9)
    assert [(e.kind, e.label) for e in events] == [("start", "Yawning"), ("end", "Yawning")]
    assert events[1].t == pytest.approx(0.9)


def test_close_ends_open_event():
    tracker = AlertTracker(persist_seconds=0.5)
    feed(tracker, "Cell Phone Usage", 0.0, 1.0)
    assert tracker.close(1.0) == [Event("end", "Cell Phone Usage", 1.0)]
    assert tracker.close(2.0) == []


@pytest.mark.parametrize("label", ["Unknown", "Safe driving", "Alert", "none", None])
def test_non_alert_labels_never_start(label):
    tracker = AlertTracker(persist_seconds=0.1)
    assert feed(tracker, label, 0.0, 5.0) == []


def test_low_confidence_does_not_count():
    tracker = AlertTracker(persist_seconds=0.5, min_confidence=0.7)
    assert feed(tracker, "Yawning", 0.0, 3.0, confidence=0.5) == []


def test_timestamps_must_increase():
    tracker = AlertTracker()
    tracker.update(1.0, "Alert", 1.0)
    with pytest.raises(ValueError):
        tracker.update(1.0, "Alert", 1.0)
