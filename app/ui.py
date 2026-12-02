"""Look and feel for the presentation layout: styles, header, big answers, alert banner, sample cards."""

import html
from pathlib import Path

import streamlit as st

from src.app.report import alert_banner, headline, image_banner

ROOT = Path(__file__).resolve().parents[1]
THUMBS = ROOT / "demo_samples/thumbs"
SCORE_NOTE = (
    "Scores are the model's probabilities, not a guarantee of correctness. "
    "On an unfamiliar camera a model can be confidently wrong."
)
NICE = {
    "Cell Phone Usage": "Phone use",
    "Gaze off road": "Looking away",
    "Eating or drinking": "Eating or drinking",
    "Talking to passenger": "Talking to passenger",
    "Alert": "Awake",
}

CSS = """
<style>
.block-container { padding-top: 2.2rem; max-width: 1500px; }
.hero { display:flex; align-items:baseline; justify-content:space-between; margin:0 0 6px 0; }
.hero h1 { font-size: 2.3rem; font-weight: 700; margin:0; letter-spacing:-0.01em; }
.pill { display:inline-block; border:1px solid #3a4c70; border-radius:20px; padding:3px 14px;
        font-size:0.9rem; color:#B7C4DA; margin-left:8px; }
.banner { padding:16px 22px; border-radius:12px; font-size:1.45rem; font-weight:600; margin:14px 0 14px 0; }
.banner.alert { background:#5A2312; color:#FFE1D2; border:1px solid #C24E1B; }
.banner.ok { background:#12372F; color:#C5EFE7; border:1px solid #2A7F73; }
.tile { background:#1B2B4A; border-radius:16px; padding:20px 26px; border:1px solid #2B3F66; }
.tile .k { font-size:0.95rem; color:#9FB0C8; letter-spacing:0.04em; margin:0 0 4px 0; }
.tile .v { font-size:2.4rem; font-weight:700; color:#F6F4EF; line-height:1.15; margin:0 0 6px 0; }
.tile .s { font-size:1.0rem; color:#B7C4DA; margin:0; }
.stepper { display:flex; gap:10px; margin:8px 0 16px 0; }
.st { padding:6px 18px; border-radius:20px; border:1px solid #3a4c70; color:#9FB0C8; font-size:1rem; }
.st.on { background:#8FD6CC; color:#101A30; font-weight:600; border-color:#8FD6CC; }
.st.done { color:#8FD6CC; border-color:#2A7F73; }
.picked { font-size:1.05rem; color:#B7C4DA; margin:4px 0 10px 0; }
.ctitle { font-weight:600; font-size:1.02rem; line-height:1.25; min-height:2.6em; margin:6px 0 2px 0; }
.csrc { font-size:0.85rem; color:#9FB0C8; margin:0 0 8px 0; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }
</style>
"""


def dataset_label(source):
    """Short dataset name for a card, without the file or session details."""
    for prefix, label in (("DMD", "DMD, frontal camera"), ("YawDD", "YawDD, mirror camera"),
                          ("State Farm", "State Farm, side view"), ("3MDAD", "3MDAD")):
        if source.startswith(prefix):
            return label
    return source.split(",")[0]


def inject_css():
    st.markdown(CSS, unsafe_allow_html=True)


def header():
    st.markdown(
        '<div class="hero"><h1>Driver monitoring</h1>'
        '<span><span class="pill">Frontal dashcam view</span><span class="pill">Runs on this computer</span></span></div>',
        unsafe_allow_html=True,
    )


def _tile(title, h, image=False, applicable=True):
    if not applicable:
        label, sub = "Not assessed", "different camera, drowsiness only"
    else:
        label = NICE.get(h["label"], h["label"])
        if h["label"] == "Unknown":
            sub = "No face found, so no guess"
        else:
            sub = "" if image else (f"{h['alerts']} alert{'s' if h['alerts'] != 1 else ''}" if h["alerts"] else "no alert")
            if h["score"] is not None:
                sub += (" - " if sub else "") + f"score {100 * h['score']:.0f}%"
            else:
                sub += (" - " if sub else "") + "rule on head angle"
            if not h.get("reliable", True):
                sub += " - uncertain"
    return (
        f'<div class="tile"><p class="k">{html.escape(title)}</p><p class="v">{html.escape(label)}</p>'
        f'<p class="s">{html.escape(sub)}</p></div>'
    )


def render_headline(result, out, applicable=True):
    """Option B: big annotated video, an alert banner, and the two big answers."""
    rows, summary = result.rows, result.summary
    alerts = summary["alerts"]
    h = headline(rows, alerts)
    is_image = summary["kind"] == "image"
    kind, text = image_banner(h) if is_image else alert_banner(alerts)
    annotated = out / summary["annotated"]
    _, mid, _ = st.columns([1, 8, 1])
    with mid:
        if annotated.suffix.lower() in (".jpg", ".png"):
            st.image(str(annotated), width="stretch")
        else:
            st.video(annotated.read_bytes())
        st.markdown(f'<div class="banner {kind}">{html.escape(text)}</div>', unsafe_allow_html=True)
        left, right = st.columns(2)
        left.markdown(_tile("Distraction", h["distraction"], is_image, applicable), unsafe_allow_html=True)
        right.markdown(_tile("Drowsiness", h["drowsiness"], is_image), unsafe_allow_html=True)
        st.caption(SCORE_NOTE)


def sample_grid(samples, prefix, selected_id):
    """Cards with a thumbnail, a title and a Choose button. Returns the id clicked, if any."""
    clicked = None
    for start in range(0, len(samples), 4):
        cols = st.columns(4)
        for col, s in zip(cols, samples[start : start + 4], strict=False):
            with col, st.container(border=True):
                thumb = THUMBS / f"{s['id']}.jpg"
                if thumb.is_file():
                    st.image(str(thumb), width="stretch")
                st.markdown(
                    f'<p class="ctitle">{html.escape(s["title"])}</p><p class="csrc">{html.escape(dataset_label(s["source"]))}</p>',
                    unsafe_allow_html=True,
                )
                chosen = s["id"] == selected_id
                if st.button(
                    "Selected" if chosen else "Choose", key=f"{prefix}_{s['id']}",
                    type="primary" if chosen else "secondary", width="stretch",
                ):
                    clicked = s["id"]
    return clicked


def scroll_to_results():
    """After a run finishes, bring the result (video, banner, tiles) into view."""
    import streamlit.components.v1 as components

    components.html(
        "<script>function go(){var t=window.parent.document.querySelectorAll('.tile');"
        "if(t.length){t[t.length-1].scrollIntoView({behavior:'smooth',block:'end'});}}"
        "setTimeout(go,400);setTimeout(go,1600);</script>",
        height=0,
    )


STEP_NAMES = ["Pick", "Analyze", "Review"]


def stepper(step):
    """Option C: a 1 Pick - 2 Analyze - 3 Review bar with the current step highlighted."""
    parts = []
    for number, name in enumerate(STEP_NAMES, 1):
        state = "on" if number == step else ("done" if number < step else "")
        parts.append(f'<span class="st {state}">{number} {name}</span>')
    st.markdown('<div class="stepper">' + "".join(parts) + "</div>", unsafe_allow_html=True)


def sample_strip(samples, prefix, selected_id, per_row=8):
    """Option A: a compact strip of small thumbnails. Returns the id clicked, if any."""
    clicked = None
    for start in range(0, len(samples), per_row):
        cols = st.columns(per_row)
        for col, s in zip(cols, samples[start : start + per_row], strict=False):
            with col:
                thumb = THUMBS / f"{s['id']}.jpg"
                if thumb.is_file():
                    st.image(str(thumb), width="stretch")
                st.markdown(f'<p class="csrc" title="{html.escape(s["title"])}">{html.escape(s["title"])}</p>', unsafe_allow_html=True)
                chosen = s["id"] == selected_id
                if st.button("Selected" if chosen else "Choose", key=f"{prefix}_{s['id']}",
                             type="primary" if chosen else "secondary", width="stretch"):
                    clicked = s["id"]
    return clicked


def render_cockpit(result, out, applicable=True):
    """Option A: banner on top, video on the left, tiles and the alert list on the right."""
    rows, summary = result.rows, result.summary
    alerts = summary["alerts"]
    h = headline(rows, alerts)
    is_image = summary["kind"] == "image"
    kind, text = image_banner(h) if is_image else alert_banner(alerts)
    st.markdown(f'<div class="banner {kind}">{html.escape(text)}</div>', unsafe_allow_html=True)
    left, right = st.columns([3, 2])
    annotated = out / summary["annotated"]
    with left:
        if annotated.suffix.lower() in (".jpg", ".png"):
            st.image(str(annotated), width="stretch")
        else:
            st.video(annotated.read_bytes())
    with right:
        st.markdown(_tile("Distraction", h["distraction"], is_image, applicable), unsafe_allow_html=True)
        st.markdown('<div style="height:10px"></div>', unsafe_allow_html=True)
        st.markdown(_tile("Drowsiness", h["drowsiness"], is_image), unsafe_allow_html=True)
        st.markdown('<div style="height:10px"></div>', unsafe_allow_html=True)
        if alerts:
            lines = "".join(
                f"<p class='s'>{a['start']:.1f} s - {('open' if a['end'] is None else format(a['end'], '.1f') + ' s')}: "
                f"{html.escape(NICE.get(a['label'], a['label']))}</p>"
                for a in sorted(alerts, key=lambda a: a["start"])[:6]
            )
        else:
            lines = "<p class='s'>none</p>" if not is_image else "<p class='s'>a photo has no alert history</p>"
        st.markdown(f'<div class="tile"><p class="k">Alerts</p>{lines}</div>', unsafe_allow_html=True)
    st.caption(SCORE_NOTE)
