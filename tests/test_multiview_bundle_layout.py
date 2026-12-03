"""Reproduce Kaggle's ZIP extraction without a remote session or real training."""

import json
import zipfile

import pytest

from src.train.bundle_layout import (
    bundle_digest,
    prepare_legacy_bundle,
    verify_bundle_payload,
)


def bundle_fixture(tmp_path, expanded):
    bundle = tmp_path / "input"
    bundle.mkdir()
    code = tmp_path / "code"
    (code / "src/train").mkdir(parents=True)
    (code / "src/__init__.py").write_text("")
    (code / "src/train/example.py").write_text("VALUE = 7\n")
    source_files = {p.relative_to(code).as_posix(): bundle_digest(p) for p in code.rglob("*.py")}
    archive = bundle / "multiview_code.zip"
    with zipfile.ZipFile(archive, "w") as z:
        for relative in sorted(source_files):
            z.write(code / relative, "project/" + relative)
    (bundle / "initial_distraction.pt").write_bytes(b"fixture weights")
    (bundle / "train_val.json").write_text('{"train": [], "val": []}')
    marker = {
        "source_files": source_files,
        "payload_sha256": {p.name: bundle_digest(p) for p in bundle.iterdir()},
    }
    marker_path = bundle / "MULTIVIEW_BUNDLE.json"
    marker_path.write_text(json.dumps(marker))
    if expanded:
        with zipfile.ZipFile(archive) as z:
            z.extractall(bundle / "multiview_code")
        archive.unlink()
    return bundle, bundle_digest(marker_path)


def test_original_archive_layout_remains_unchanged(tmp_path):
    bundle, expected = bundle_fixture(tmp_path, expanded=False)
    assert prepare_legacy_bundle(bundle, tmp_path / "stage", expected) == bundle.resolve()
    assert not (tmp_path / "stage").exists()


def test_extracted_layout_normalizes_for_legacy_payload_checks(tmp_path):
    bundle, expected = bundle_fixture(tmp_path, expanded=True)
    original_marker = (bundle / "MULTIVIEW_BUNDLE.json").read_bytes()
    marker, source = verify_bundle_payload(bundle, expected)
    assert source == bundle / "multiview_code/project"
    target = prepare_legacy_bundle(bundle, tmp_path / "stage", expected)
    normalized, source = verify_bundle_payload(target)
    assert source is None
    assert normalized["source_files"] == marker["source_files"]
    assert normalized["source_container_transport"]["source_bytes_changed"] is False
    # The old uploaded helper's exact verification loop now succeeds as well.
    for name, digest in normalized["payload_sha256"].items():
        assert bundle_digest(target / name) == digest
    with zipfile.ZipFile(target / "multiview_code.zip") as z:
        original = bundle / "multiview_code/project/src/train/example.py"
        assert z.read("project/src/train/example.py") == original.read_bytes()
    assert (bundle / "MULTIVIEW_BUNDLE.json").read_bytes() == original_marker
    assert not (bundle / "multiview_code.zip").exists()
    first = bundle_digest(target / "MULTIVIEW_BUNDLE.json")
    assert prepare_legacy_bundle(bundle, tmp_path / "stage", expected) == target
    assert bundle_digest(target / "MULTIVIEW_BUNDLE.json") == first


@pytest.mark.parametrize("changed", ["source", "payload", "extra_source"])
def test_extracted_layout_rejects_modified_bytes_or_inventory(tmp_path, changed):
    bundle, expected = bundle_fixture(tmp_path, expanded=True)
    if changed == "source":
        (bundle / "multiview_code/project/src/train/example.py").write_text("VALUE = 8\n")
    elif changed == "payload":
        (bundle / "initial_distraction.pt").write_bytes(b"different weights")
    else:
        (bundle / "multiview_code/project/src/extra.py").write_text("VALUE = 0\n")
    with pytest.raises(ValueError, match="hash mismatch|inventory differs"):
        prepare_legacy_bundle(bundle, tmp_path / "stage", expected)


def test_wrong_marker_and_missing_source_are_rejected(tmp_path):
    bundle, expected = bundle_fixture(tmp_path, expanded=True)
    with pytest.raises(ValueError, match="pinned bundle marker"):
        verify_bundle_payload(bundle, "0" * 64)
    (bundle / "multiview_code/project/src/train/example.py").unlink()
    with pytest.raises(ValueError, match="inventory differs"):
        verify_bundle_payload(bundle, expected)
