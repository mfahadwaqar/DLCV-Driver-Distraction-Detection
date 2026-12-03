"""Add more test photos to demo_samples/ without rebuilding it.

python scripts/add_demo_photos.py [--per-class 3] [--limits 2]

Picks State Farm test photos (side view) that are not in the manifest yet, runs each through the real
pipeline, and keeps only those where the result matches the true label. With --limits N it also adds
N 3MDAD photos per other-camera view that the model gets wrong, labelled as limits.
Then rewrites the thumbnails and demo_samples/README.md.
"""

import argparse
import csv
import json
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.build_demo_samples import CONFIG, FINAL_MODEL, OUT, SF_NAMES, T23  # noqa: E402

CLASSES = (
    (1, "sf_phone", "Phone use, side photo", "A State Farm test photo. Expect Cell Phone Usage."),
    (2, "sf_drinking", "Drinking, side photo", "A State Farm test photo. Expect Eating or drinking."),
    (3, "sf_other", "Other object, side photo", "A State Farm test photo, such as adjusting the radio. Expect Other object."),
    (0, "sf_safe", "Safe driving, side photo", "A State Farm test photo. Expect Safe driving."),
)
CAMERAS = (("RGB2", "limit_front", "Other camera (frontal-oblique)"), ("RGB1", "limit_side", "Other camera (side and wide)"))


def used_sources():
    names = set()
    for f in ("manifest.json", "manifest_full.json"):
        p = OUT / f
        if p.is_file():
            names |= {e["source"].split()[-1] for e in json.loads(p.read_text())}
    return names


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-class", type=int, default=3)
    ap.add_argument("--limits", type=int, default=2)
    args = ap.parse_args()

    from src.pipeline.cli import analyze
    from src.pipeline.observe import RealBackend

    manifest_path = OUT / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    taken = used_sources()
    backend = RealBackend(ROOT, {**CONFIG, "distraction_model_dir": FINAL_MODEL}, "image")
    (OUT / "photos").mkdir(exist_ok=True)
    (OUT / "limits").mkdir(exist_ok=True)

    def run(src):
        with tempfile.TemporaryDirectory() as tmp:
            dst = Path(tmp) / f"photo{src.suffix}"
            shutil.copy(src, dst)
            res = analyze(dst, Path(tmp) / "run", {**CONFIG, "distraction_model_dir": FINAL_MODEL}, backend=backend)
            return res.rows[0]["distraction"]["label"]

    def keep(entry, src, folder):
        shutil.copy(src, OUT / folder / Path(entry["file"]).name)
        manifest.append(entry)
        manifest_path.write_text(json.dumps(manifest, indent=2))
        print("KEEP", entry["id"], "->", entry["observed"], flush=True)

    rows = list(csv.DictReader((T23 / "state_farm_finetuned/predictions.csv").open()))
    for key, base, title, desc in CLASSES:
        good = [r for r in rows if int(r["label"]) == key and int(r["prediction"]) == key
                and Path(r["path"]).name not in taken]
        step = max(1, len(good) // (args.per_class * 3))
        kept, n = 0, 0
        for r in good[::step]:
            if kept >= args.per_class:
                break
            src = ROOT / "data/state_farm/prepared" / r["path"]
            got = run(src)
            if got != SF_NAMES[key]:
                print("DROP", base, src.name, "got", got, flush=True)
                continue
            kept += 1
            n += 1
            cid = f"{base}_x{n}"
            keep({"id": cid, "file": f"photos/{cid}{src.suffix}", "kind": "photo", "category": "works",
                  "title": title, "description": desc, "source": f"State Farm test photo {src.name}",
                  "held_out": "State Farm test driver; the final model never saw the test drivers.",
                  "model": FINAL_MODEL, "expected": SF_NAMES[key], "observed": got}, src, "photos")
            taken.add(src.name)

    if args.limits:
        l_rows = list(csv.DictReader((T23 / "3mdad_finetuned/predictions.csv").open()))
        for cam, base, title in CAMERAS:
            wrong = [r for r in l_rows if (f"-{cam}" in r["path"] or f"/{cam}/" in r["path"])
                     and r["label"] != r["prediction"] and int(r["label"]) in (1, 2)
                     and Path(r["path"]).name not in taken]
            step = max(1, len(wrong) // (args.limits * 3))
            kept = 0
            for r in wrong[::step]:
                if kept >= args.limits:
                    break
                src = ROOT / "data/3mdad/source" / r["path"]
                if not src.is_file():
                    continue
                got, true = run(src), SF_NAMES[int(r["label"])]
                if got == true:
                    print("DROP (model was right)", src.name, flush=True)
                    continue
                kept += 1
                cid = f"{base}_x{kept}"
                keep({"id": cid, "file": f"limits/{cid}{src.suffix}", "kind": "photo", "category": "limit",
                      "title": title, "description": "A 3MDAD test photo from a camera angle the model was not trained on. "
                      "The label is expected to be wrong.", "source": f"3MDAD test photo {src.name}",
                      "held_out": "3MDAD test driver; the model never trained on 3MDAD.",
                      "model": FINAL_MODEL, "expected": f"True action: {true}", "observed": got}, src, "limits")
                taken.add(src.name)
    backend.close()

    from scripts.make_demo_thumbnails import main as make_thumbs
    from scripts.write_demo_readme import main as write_readme

    make_thumbs()
    write_readme()
    print("manifest now has", len(manifest), "samples")


if __name__ == "__main__":
    main()
