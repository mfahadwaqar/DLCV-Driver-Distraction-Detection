"""Stream-extract selected DMD videos from the local tar.gz archives.

Usage: python scripts/extract_dmd_videos.py [--views face body] 
Only members matching the requested views (plus annotations) are written under
data/dmd/prepared/. Existing files are kept.
"""
import argparse
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--views", nargs="+", default=["face", "body"])
    parser.add_argument("--archives", nargs="+", default=None)
    args = parser.parse_args()
    incoming = ROOT / "data/dmd/incoming"
    out = ROOT / "data/dmd/prepared"
    archives = [incoming / a for a in args.archives] if args.archives else sorted(incoming.glob("*.tar.gz"))
    wanted = tuple(f"_rgb_{v}.mp4" for v in args.views)
    for archive in archives:
        kind = "drowsiness" if "drowsiness" in archive.name else "distraction"
        # drowsiness: face view only (eyes/mouth); distraction: body view only
        views = ("_rgb_face.mp4",) if kind == "drowsiness" else ("_rgb_body.mp4",)
        views = tuple(v for v in views if v in wanted)
        print("scan", archive.name, flush=True)
        with tarfile.open(archive, "r|gz") as tar:
            for member in tar:
                if not member.isfile() or not member.name.endswith(views):
                    continue
                target = out / kind / member.name
                if target.exists() and target.stat().st_size == member.size:
                    continue
                target.parent.mkdir(parents=True, exist_ok=True)
                with tar.extractfile(member) as src, open(target, "wb") as dst:
                    while chunk := src.read(1 << 22):
                        dst.write(chunk)
                print("wrote", target.relative_to(ROOT), member.size, flush=True)


if __name__ == "__main__":
    main()
