from app.ui import _tile, alert_list, dataset_label


def test_calm_status_is_plain_words_with_no_score():
    h = {"label": "Alert", "alerts": 0, "score": 0.9}
    html = _tile("Drowsiness", h)
    assert "Awake" in html and "no alert" in html and "%" not in html
    html = _tile("Distraction", {"label": "Other object", "alerts": 0, "score": 0.79, "reliable": True})
    assert "Attentive" in html and "Other object" not in html and "%" not in html


def test_detection_shows_label_alert_count_and_confidence():
    html = _tile("Distraction", {"label": "Cell Phone Usage", "alerts": 3, "score": 0.87})
    assert "Phone use" in html and "3 alerts" in html and "confidence 87%" in html
    assert "from head angle" in _tile("Distraction", {"label": "Gaze off road", "alerts": 1, "score": None})


def test_dataset_labels_are_short():
    assert dataset_label("DMD gA/5 session s2, 35-65 s") == "DMD, frontal camera"
    assert dataset_label("State Farm test photo img_1.jpg") == "State Farm, side view"


def test_unknown_explains_missing_face_and_photo_tiles_skip_alert_count():
    html = _tile("Drowsiness", {"label": "Unknown", "alerts": 0, "score": 0.0}, image=True)
    assert "No face found" in html and "no alert" not in html
    html = _tile("Distraction", {"label": "Cell Phone Usage", "alerts": 0, "score": 1.0}, image=True)
    assert "confidence 100%" in html and "alert" not in html.split("confidence")[0].split("Phone use")[1]


def test_unreliable_calm_guess_warns_and_other_camera_is_not_assessed():
    h = {"label": "Other object", "alerts": 0, "score": 0.64, "reliable": False}
    assert "unreliable" in _tile("Distraction", h)
    html = _tile("Distraction", h, applicable=False)
    assert "Not assessed" in html and "drowsiness only" in html
    assert "unreliable" not in _tile("Distraction", {"label": "Safe driving", "alerts": 0, "score": 0.9, "reliable": True})
    assert "unreliable" not in _tile("Drowsiness", {"label": "Alert", "alerts": 0, "score": 0.9, "reliable": False})


def test_alert_list_in_plain_language():
    assert "Nothing to report" in alert_list([], False)
    assert alert_list([], True) == ""
    html = alert_list([{"label": "Cell Phone Usage", "start": 4.0, "end": 9.5}, {"label": "Yawning", "start": 12.0, "end": None}], False)
    assert "4.0 s to 9.5 s" in html and "Phone use" in html and "12.0 s to the end" in html
