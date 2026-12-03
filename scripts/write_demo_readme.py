"""Write demo_samples/README.md from demo_samples/manifest.json.

python scripts/write_demo_readme.py
"""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SAMPLES = ROOT / "demo_samples"


def table(rows):
    lines = ["| File | What it shows | Source | Expected | When tested |", "| --- | --- | --- | --- | --- |"]
    for e in rows:
        lines.append(f"| `{e['file']}` | {e['title']}: {e['description']} | {e['source']} | {e['expected']} | {e['observed']} |")
    return "\n".join(lines)


def main():
    manifest = json.loads((SAMPLES / "manifest.json").read_text())
    works_video = [e for e in manifest if e["category"] == "works" and e["kind"] == "video"]
    works_photo = [e for e in manifest if e["category"] == "works" and e["kind"] == "photo"]
    limits = [e for e in manifest if e["category"] == "limit"]
    limits_section = (
        "## Limits: other camera angles (3MDAD)\n\nThese are expected to be **wrong**. They show that distraction only "
        "works on camera views it was trained on.\n\n" + table(limits) + "\n\n"
        if limits else ""
    )
    photo_section = (
        "## Works: photos (State Farm side view)\n\n" + table(works_photo) + "\n\n" if works_photo else ""
    )
    text = f"""# Demo samples

Clips and photos taken from **held-out test data**, only from camera views the models were trained on, and run
through the real pipeline before being kept. Only clips whose result was clean (the expected alert and no extra
alerts) were kept.
Open the app, choose **Analyze a clip**, then **Sample from the test data**. Each sample sets the right
distraction model automatically and shows what it should produce.

## Works: videos (several drivers, DMD and YawDD)

{table(works_video)}

{photo_section}{limits_section}## Notes

- **Clean results only.** "When tested" lists every alert the pipeline raised; for every sample it is the expected
  alert and nothing else. Clips with a stray extra alert were left out of this set.
- **Extra clips.** `demo_samples/extra/` holds a few more tested clips (YawDD mirror camera, State Farm photos)
  for the side demo. Upload them with "Upload your own". They are not part of the main story.
- **Held out means held out.** DMD clips use the distraction model that was *not* trained on that driver
  (leave-one-driver-out). The eye and yawn models never trained on DMD. YawDD, State Farm and 3MDAD samples
  come from test drivers the models did not see.
- **Some samples were rejected.** Candidates that did not show the expected result (for example texting clips,
  where the model raised no phone alert) are not in this folder, so this is a curated set, not a random draw.
  The full, unfiltered numbers are in `docs/FINAL_RESULTS.md`.
- **Data licences.** The media come from public research datasets (DMD, YawDD, State Farm, 3MDAD; 3MDAD is
  CC BY-NC-ND 4.0 and its copy here is a private research subset). Use them for this coursework only and do not
  publish or redistribute them. This folder is excluded from git for that reason.
- **Story for the presentation.** With limited data and time the system learned the views it was given. Better
  results need a variety of camera angles, drivers and vehicles, including truck cabs, which were out of reach
  here.

Rebuild with `python scripts/build_demo_samples.py` (about 12 minutes; it re-checks every sample).
"""
    (SAMPLES / "README.md").write_text(text, encoding="utf-8")
    print("wrote", SAMPLES / "README.md")


if __name__ == "__main__":
    main()
