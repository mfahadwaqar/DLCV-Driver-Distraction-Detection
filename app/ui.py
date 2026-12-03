"""Look and feel for the presentation layout: styles, header, big answers, alert banner, sample cards."""

import html
from pathlib import Path

import streamlit as st

from src.app.report import CALM, alert_banner, headline, image_banner, nice

ROOT = Path(__file__).resolve().parents[1]
THUMBS = ROOT / "demo_samples/thumbs"
SCORE_NOTE = (
    "Confidence is the model's probability, not a guarantee. Every score and the full timeline are under Details."
)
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
        '<span><span class="pill">Driver-facing camera</span><span class="pill">Runs on this computer</span></span></div>',
        unsafe_allow_html=True,
    )


def _tile(title, h, image=False, applicable=True):
    """One plain answer per head: what was detected, or a calm status. A score only appears with a detection."""
    label_in = h["label"]
    if not applicable:
        label, sub = "Not assessed", "different camera, drowsiness only"
    elif label_in == "Unknown":
        label, sub = "No face found", "so no guess"
    elif label_in in CALM or (not image and not h["alerts"]):
        label = "Awake" if title == "Drowsiness" else "Attentive"
        sub = "no alert"
        if title == "Distraction" and not h.get("reliable", True):
            sub = "unfamiliar view, distraction may be unreliable"
    else:
        label = nice(label_in)
        sub = "" if image else f"{h['alerts']} alert{'s' if h['alerts'] != 1 else ''}"
        if h["score"] is not None:
            sub += (" - " if sub else "") + f"confidence {100 * h['score']:.0f}%"
        else:
            sub += (" - " if sub else "") + "from head angle"
    return (
        f'<div class="tile"><p class="k">{html.escape(title)}</p><p class="v">{html.escape(label)}</p>'
        f'<p class="s">{html.escape(sub)}</p></div>'
    )


def alert_list(alerts, is_image):
    """Plain list of what happened and when."""
    if is_image:
        return ""
    if not alerts:
        return '<div class="tile"><p class="k">What happened</p><p class="s">Nothing to report in this clip.</p></div>'
    lines = "".join(
        f"<p class='s'>{a['start']:.1f} s to {('the end' if a['end'] is None else format(a['end'], '.1f') + ' s')}: "
        f"<b>{html.escape(nice(a['label']))}</b></p>"
        for a in sorted(alerts, key=lambda a: a["start"])[:6]
    )
    return f'<div class="tile"><p class="k">What happened</p>{lines}</div>'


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
        listing = alert_list(alerts, is_image)
        if listing:
            st.markdown('<div style="height:10px"></div>' + listing, unsafe_allow_html=True)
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
                    f'<p class="ctitle">{html.escape(s.get("card", s["title"]))}</p>'
                    f'<p class="csrc">Held-out test, {html.escape(dataset_label(s["source"]).split(", ", 1)[-1] if ", " in dataset_label(s["source"]) else "other camera view")}</p>',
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
