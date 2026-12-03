import hashlib

from scripts.check_yawdd_download import inspect_inputs


def label_fixture(root):
    path = root / "data/yawdd_plus/dataset.zip"
    path.parent.mkdir(parents=True)
    path.write_bytes(b"verified label fixture")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_missing_original_video_is_an_actionable_download_prerequisite(tmp_path):
    digest = label_fixture(tmp_path)
    report = inspect_inputs(tmp_path, annotation_sha256=digest)
    assert report["annotation_release_hash_matches"]
    assert not report["video_archive_present"]
    assert not report["ready_for_intake"]
    assert "IEEE DataPort" in report["next_action"]


def test_saved_html_is_rejected_even_when_named_as_video_archive(tmp_path):
    digest = label_fixture(tmp_path)
    archive = tmp_path / "data/yawdd/source/YawDD.rar.gz"
    archive.parent.mkdir(parents=True)
    archive.write_bytes(b"<html>Sign in or read instructions</html>" + b" " * 1_048_576)
    report = inspect_inputs(tmp_path, annotation_sha256=digest)
    assert report["video_archive_present"]
    assert report["video_archive_header"] is None
    assert not report["ready_for_intake"]


def test_archive_header_never_establishes_integrity_or_training_readiness(tmp_path):
    digest = label_fixture(tmp_path)
    archive = tmp_path / "data/yawdd/source/YawDD.rar.gz"
    archive.parent.mkdir(parents=True)
    archive.write_bytes(b"\x1f\x8b" + b"\0" * 1_048_576)
    report = inspect_inputs(tmp_path, annotation_sha256=digest)
    assert report["ready_for_intake"]
    assert not report["video_archive_integrity_verified"]
    assert not report["frame_alignment_verified"]
    assert not report["ready_for_training"]
    assert "integrity" in report["next_action"]


def test_wrong_label_release_blocks_intake(tmp_path):
    label_fixture(tmp_path)
    report = inspect_inputs(tmp_path, annotation_sha256="0" * 64)
    assert not report["annotation_release_hash_matches"]
    assert not report["ready_for_intake"]
