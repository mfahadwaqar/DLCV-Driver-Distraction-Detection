"""Write demo_samples/thumbs/<id>.jpg (480x270) for every sample in the manifest.

python scripts/make_demo_thumbnails.py
Videos use a frame 40% into the clip; photos are centre-cropped to 16:9.
"""

import json
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
SAMPLES = ROOT / "demo_samples"
W, H = 480, 270


def cover(img):
    h, w = img.shape[:2]
    scale = max(W / w, H / h)
    img = cv2.resize(img, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
    y, x = (img.shape[0] - H) // 2, (img.shape[1] - W) // 2
    return img[y : y + H, x : x + W]


def main():
    manifest = json.loads((SAMPLES / "manifest.json").read_text())
    out = SAMPLES / "thumbs"
    out.mkdir(exist_ok=True)
    made = 0
    for e in manifest:
        path = SAMPLES / e["file"]
        if e["kind"] == "video":
            cap = cv2.VideoCapture(str(path))
            total = cap.get(cv2.CAP_PROP_FRAME_COUNT)
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(total * 0.4))
            ok, img = cap.read()
            cap.release()
        else:
            img = cv2.imread(str(path))
            ok = img is not None
        if ok:
            cv2.imwrite(str(out / f"{e['id']}.jpg"), cover(img), [cv2.IMWRITE_JPEG_QUALITY, 88])
            made += 1
    print(f"wrote {made} thumbnails to {out}")


if __name__ == "__main__":
    main()
