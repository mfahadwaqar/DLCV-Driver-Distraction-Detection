"""Verify packed/extracted code and normalize Kaggle inputs for legacy runners."""

import hashlib
import json
import shutil
import zipfile
from pathlib import Path, PurePosixPath


def bundle_digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def bundle_member(root, name):
    relative = PurePosixPath(name)
    root = Path(root).resolve()
    if relative.is_absolute() or ".." in relative.parts or "\\" in name:
        raise ValueError(f"Unsafe bundle member: {name}")
    target = (root / name).resolve()
    if not target.is_relative_to(root):
        raise ValueError(f"Bundle member escapes its root: {name}")
    return target


def verify_bundle_payload(bundle, expected_marker_sha256=None):
    """Authenticate original bytes, using the source manifest if Kaggle removed the ZIP."""
    bundle = Path(bundle)
    marker_path = bundle / "MULTIVIEW_BUNDLE.json"
    if expected_marker_sha256 and bundle_digest(marker_path) != expected_marker_sha256:
        raise ValueError("Wrong pinned bundle marker")
    marker = json.loads(marker_path.read_text(encoding="utf-8"))
    expanded_code = None
    for name, expected in marker["payload_sha256"].items():
        path = bundle_member(bundle, name)
        if name == "multiview_code.zip" and not path.is_file():
            candidates = [bundle / "multiview_code/project", bundle / "project"]
            matches = [p for p in candidates if p.is_dir()]
            source_files = marker.get("source_files", {})
            if len(matches) != 1 or not source_files:
                raise ValueError(
                    "Code ZIP is absent and no authenticated extracted source was found"
                )
            expanded_code = matches[0]
            actual = {p.relative_to(expanded_code).as_posix() for p in expanded_code.rglob("*.py")}
            if actual != set(source_files):
                raise ValueError("Extracted source inventory differs from the pinned manifest")
            for relative, digest in source_files.items():
                source = bundle_member(expanded_code, relative)
                if not source.is_file() or bundle_digest(source) != digest:
                    raise ValueError(f"Extracted source hash mismatch: {relative}")
        elif not path.is_file() or bundle_digest(path) != expected:
            raise ValueError(f"Payload hash mismatch: {name}")
    return marker, expanded_code


def prepare_legacy_bundle(bundle, staging_root, expected_marker_sha256):
    """Create a deterministic transport copy; retain checks on every source/payload file.

    The existing uploaded runner expects a ZIP. Repack only already-authenticated
    source, change only that container hash, and keep a record of the pinned
    original marker. Original input, model, labels and recipe are not modified.
    """
    bundle = Path(bundle).resolve()
    marker, source_root = verify_bundle_payload(bundle, expected_marker_sha256)
    if source_root is None:
        return bundle
    target = Path(staging_root).resolve() / ("extracted-v1-" + expected_marker_sha256)
    if target == bundle or target.is_relative_to(bundle):
        raise ValueError("Compatibility output must be outside the original input")
    target.mkdir(parents=True, exist_ok=True)
    archive = target / "multiview_code.zip"
    temporary = archive.with_suffix(".zip.partial")
    with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_STORED) as z:
        for relative in sorted(marker["source_files"]):
            data = bundle_member(source_root, relative).read_bytes()
            if hashlib.sha256(data).hexdigest() != marker["source_files"][relative]:
                raise ValueError(f"Source changed during packaging: {relative}")
            info = zipfile.ZipInfo("project/" + relative, date_time=(1980, 1, 1, 0, 0, 0))
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            info.compress_type = zipfile.ZIP_STORED
            z.writestr(info, data)
    temporary.replace(archive)
    for name in marker["payload_sha256"]:
        if name != "multiview_code.zip":
            destination = bundle_member(target, name)
            destination.parent.mkdir(parents=True, exist_ok=True)
            if (
                not destination.exists()
                or bundle_digest(destination) != marker["payload_sha256"][name]
            ):
                shutil.copy2(bundle_member(bundle, name), destination)
    original_archive_hash = marker["payload_sha256"]["multiview_code.zip"]
    marker["payload_sha256"]["multiview_code.zip"] = bundle_digest(archive)
    marker["source_container_transport"] = {
        "reason": "Kaggle extracted the uploaded ZIP; authenticated source repackaged locally",
        "original_marker_sha256": expected_marker_sha256,
        "original_archive_sha256": original_archive_hash,
        "source_bytes_changed": False,
    }
    marker_path = target / "MULTIVIEW_BUNDLE.json"
    marker_path.write_text(json.dumps(marker, indent=2), encoding="utf-8")
    verify_bundle_payload(target)
    print("Verified Kaggle-extracted source; prepared compatible bundle:", target, flush=True)
    return target
