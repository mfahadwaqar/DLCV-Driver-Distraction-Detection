import matplotlib

matplotlib.use("Agg")
import pytest

from src.app.report import (
    DIST_NAMES,
    alerts_table,
    frame_detail,
    summarize,
    time_shares,
    timeline_figure,
)


def row(t, dist="Safe driving", drow="Alert", faces=1, probs=(0.9, 0.05, 0.02, 0.02, 0.01), ear=0.3, mar=0.1):
    return {
        "t": t, "faces": faces, "ear": ear, "mar": mar, "pitch": -5.0, "yaw": 2.0, "rules_state": 0,
        "latency_ms": 100.0 + t, "eye": "Open eye", "yawn": "No yawn",
        "distraction": {"label": dist, "confidence": max(probs), "reliable": True, "evidence": ["classifier safe"], "raw": dist},
        "drowsiness": {"label": drow, "confidence": 0.9},
        "predictions": {
            "distraction": {"probabilities": list(probs)},
            "eye_state": {"probabilities": [0.8, 0.2]},
            "yawning": {"probabilities": [0.7, 0.3]},
        },
        "events": [],
    }


ROWS = [row(0.0), row(0.5, dist="Cell Phone Usage", probs=(0.1, 0.8, 0.05, 0.03, 0.02)),
        row(1.0, dist="Cell Phone Usage", drow="Yawning"), row(1.5, drow="Unknown", faces=0)]
ALERTS = [{"head": "distraction", "label": "Cell Phone Usage", "start": 0.5, "end": 1.2},
          {"head": "drowsiness", "label": "Yawning", "start": 1.0, "end": None}]


def test_time_shares_sum_to_one_hundred():
    shares = time_shares(ROWS, "distraction")
    assert shares["Cell Phone Usage"] == pytest.approx(50.0)
    assert sum(shares.values()) == pytest.approx(100.0)


def test_summary_counts_faces_alerts_and_latency():
    s = summarize(ROWS, ALERTS)
    assert s["samples"] == 4 and s["face_found_pct"] == pytest.approx(75.0)
    assert s["alerts_per_label"] == {"Cell Phone Usage": 1, "Yawning": 1}
    assert s["latency_ms_p50"] == pytest.approx(101.0, abs=1.0)
    assert s["duration_s"] == pytest.approx(1.5)


def test_alerts_table_marks_open_alerts():
    table = alerts_table(ALERTS)
    assert table[0]["duration_s"] == pytest.approx(0.7)
    assert table[1]["end"] == "still active at end" and table[1]["duration_s"] is None


def test_frame_detail_exposes_scores_with_class_names():
    d = frame_detail(ROWS[1])
    assert list(d["distraction_scores"]) == DIST_NAMES
    assert d["distraction_scores"]["Phone"] == pytest.approx(0.8)
    assert d["eye_closed_score"] == pytest.approx(0.2) and d["yawn_score"] == pytest.approx(0.3)
    assert d["distraction_label"] == "Cell Phone Usage" and d["reliable"] is True


def test_timeline_figure_builds_for_video_and_for_a_single_row():
    assert timeline_figure(ROWS, ALERTS, {"ear": 0.15, "mar": 0.3}) is not None
    assert timeline_figure(ROWS[:1], [], {"ear": 0.15, "mar": 0.3}) is not None
    assert timeline_figure([], [], {}) is None


def test_rule_based_gaze_has_no_model_score():
    r = row(0.0, dist="Gaze off road")
    r["distraction"]["confidence"] = 1.0
    d = frame_detail(r)
    assert d["distraction_is_rule"] is True
    assert frame_detail(ROWS[1])["distraction_is_rule"] is False


from src.app.report import alert_banner, headline  # noqa: E402


def test_alert_banner_text_and_kind():
    assert alert_banner([]) == ("ok", "Driver attentive and awake: no alerts")
    kind, text = alert_banner(ALERTS)
    assert kind == "alert" and text.startswith("Phone use detected at 0.5 s") and "other type" in text
    kind, text = alert_banner(ALERTS[:1])
    assert text == "Phone use detected at 0.5 s"


def test_headline_prefers_the_alerted_label_and_reports_a_score():
    h = headline(ROWS, ALERTS)
    assert h["distraction"]["label"] == "Cell Phone Usage" and h["distraction"]["alerts"] == 1
    assert h["distraction"]["score"] == pytest.approx(0.8, abs=0.1)
    assert h["drowsiness"]["label"] == "Yawning" and h["drowsiness"]["alerts"] == 1
    assert h["drowsiness"]["detail"].startswith("peak eyes-closed score")


def test_headline_without_alerts_uses_the_most_common_label():
    h = headline([row(0.0), row(0.5), row(1.0, dist="Other object")], [])
    assert h["distraction"]["label"] == "Safe driving" and h["distraction"]["alerts"] == 0
    assert h["drowsiness"]["label"] == "Alert"


def test_headline_gaze_is_a_rule_so_no_score():
    rows = [row(0.0, dist="Gaze off road"), row(0.5, dist="Gaze off road")]
    h = headline(rows, [{"head": "distraction", "label": "Gaze off road", "start": 0.0, "end": 1.0}])
    assert h["distraction"]["label"] == "Gaze off road" and h["distraction"]["score"] is None


from src.app.report import image_banner  # noqa: E402


def test_image_banner_reports_what_was_detected():
    h = {"distraction": {"label": "Cell Phone Usage", "alerts": 0, "score": 1.0},
         "drowsiness": {"label": "Unknown", "alerts": 0, "score": 0.0}}
    assert image_banner(h) == ("alert", "Detected: Phone use")
    h["drowsiness"]["label"] = "Yawning"
    assert image_banner(h) == ("alert", "Detected: Phone use and yawning")
    calm = {"distraction": {"label": "Safe driving", "alerts": 0, "score": 0.9},
            "drowsiness": {"label": "Alert", "alerts": 0, "score": 0.9}}
    assert image_banner(calm) == ("ok", "Driver attentive and awake")


def test_headline_flags_a_guess_with_no_supporting_evidence_as_uncertain():
    def guess(t):
        r = row(t, dist="Other object")
        r["distraction"]["reliable"] = False
        return r

    h = headline([guess(0.0), guess(0.5), guess(1.0)], [])
    assert h["distraction"]["label"] == "Other object" and h["distraction"]["reliable"] is False
    sure = headline([row(0.0), row(0.5)], [])
    assert sure["distraction"]["reliable"] is True and sure["drowsiness"]["reliable"] is True
