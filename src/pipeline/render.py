"""Overlay drawing for annotated output."""

import cv2

from src.demo.objects import draw_objects

GREEN, WHITE, RED, AMBER = (0, 220, 0), (255, 255, 255), (0, 0, 220), (0, 190, 255)


def _fmt(value, spec):
    return "n/a" if value is None else format(value, spec)


def draw(frame, obs, active):
    for name, (x1, y1, x2, y2) in obs["boxes"].items():
        cv2.rectangle(frame, (x1, y1), (x2, y2), GREEN, 2)
        cv2.putText(frame, name, (x1, max(12, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, GREEN, 1)
    draw_objects(frame, obs["objects"])
    d, w = obs["distraction"], obs["drowsiness"]
    note = "" if d["reliable"] else " (uncertain)"
    lines = [
        (f"Distraction: {d['label']}{note}  [raw: {d['raw']}]", AMBER if note else WHITE),
        (f"Drowsiness: {w['label']}  eye={obs['eye']} yawn={obs['yawn']}", WHITE),
        (
            f"EAR {_fmt(obs['ear'], '.2f')}  MAR {_fmt(obs['mar'], '.2f')}  "
            f"pitch {_fmt(obs['pitch'], '+.0f')}  yaw {_fmt(obs['yaw'], '+.0f')}",
            WHITE,
        ),
    ]
    panel = frame.copy()
    cv2.rectangle(panel, (0, 0), (frame.shape[1], 14 + 24 * len(lines)), (0, 0, 0), -1)
    cv2.addWeighted(panel, 0.65, frame, 0.35, 0, frame)
    for i, (text, color) in enumerate(lines):
        cv2.putText(frame, text, (8, 22 + 24 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
    if active:
        text = "ALERT: " + " | ".join(sorted(active.values()))
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
        y = frame.shape[0] - 14
        cv2.rectangle(frame, (4, y - th - 10), (min(frame.shape[1] - 4, tw + 20), y + 8), RED, -1)
        cv2.putText(frame, text, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.8, WHITE, 2)
