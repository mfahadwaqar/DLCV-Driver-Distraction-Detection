from app.ui import _tile, dataset_label


def test_drowsiness_tile_says_awake_and_hides_peak_scores():
    h = {"label": "Alert", "alerts": 0, "score": 0.9, "detail": "peak eyes-closed score 100%, peak yawn score 16%"}
    html = _tile("Drowsiness", h)
    assert "Awake" in html and "peak" not in html and "no alert" in html


def test_distraction_tile_shows_score_or_rule_text():
    assert "score 87%" in _tile("Distraction", {"label": "Cell Phone Usage", "alerts": 3, "score": 0.87})
    assert "Phone use" in _tile("Distraction", {"label": "Cell Phone Usage", "alerts": 3, "score": 0.87})
    assert "rule on head angle" in _tile("Distraction", {"label": "Gaze off road", "alerts": 1, "score": None})


def test_dataset_labels_are_short():
    assert dataset_label("DMD gA/5 session s2, 35-65 s") == "DMD, frontal camera"
    assert dataset_label("State Farm test photo img_1.jpg") == "State Farm, side view"


def test_unknown_drowsiness_explains_missing_face_and_photo_tiles_skip_alert_count():
    html = _tile("Drowsiness", {"label": "Unknown", "alerts": 0, "score": 0.0}, image=True)
    assert "No face found" in html and "no alert" not in html
    html = _tile("Distraction", {"label": "Cell Phone Usage", "alerts": 0, "score": 1.0}, image=True)
    assert "score 100%" in html and "no alert" not in html


def test_uncertain_guess_is_tagged_and_not_assessed_camera_is_explained():
    h = {"label": "Other object", "alerts": 0, "score": 0.64, "reliable": False}
    html = _tile("Distraction", h)
    assert "uncertain" in html and "score 64%" in html
    html = _tile("Distraction", h, applicable=False)
    assert "Not assessed" in html and "Other object" not in html and "drowsiness only" in html
    assert "uncertain" not in _tile("Distraction", {"label": "Safe driving", "alerts": 0, "score": 0.9, "reliable": True})
