"""Driver monitoring: local web app.

Run from the project folder:
    .\\.venv\\Scripts\\python.exe -m streamlit run app/main.py
Opens http://localhost:8501. Everything runs on this computer; nothing is uploaded anywhere.
"""

import json
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from app import ui  # noqa: E402

from src.app.report import (  # noqa: E402
    alerts_table,
    frame_detail,
    summarize,
    timeline_figure,
)

IMAGE_TYPES = ["jpg", "jpeg", "png", "bmp", "webp"]
VIDEO_TYPES = ["mp4", "avi", "mov", "mkv"]
SCORE_NOTE = (
    "Scores are the model's probabilities, not a guarantee of correctness. "
    "On an unfamiliar camera a model can be confidently wrong."
)
LIMITS = """
**What this system is built for.** Distraction was trained on two camera views: a frontal in-cabin dashcam (DMD)
and State Farm-style side-view photos. It failed on other camera angles in our tests (3MDAD: macro-F1 0.18).
Drowsiness (eyes closed, yawning) transferred better across cameras. "Talking to passenger" is weak and
shown but never alerted. Head turn is head orientation, not eye gaze. Heavy blur, heavy noise or a sideways
clip can cause false alerts. **No accuracy is claimed for an uploaded clip**; accuracy appears only where
ground-truth labels exist (see "Labeled test clips" and "Results and limits").
"""

st.set_page_config(page_title="Driver monitoring", layout="wide")


# ------------------------------------------------------------------ shared helpers


def load_config(fps=None):
    config = json.loads((ROOT / "configs/final_pipeline.json").read_text())
    if fps:
        config["inference_fps"] = fps
    return config


@st.cache_resource(show_spinner="Loading the models (about 15 s, once per setting)...")
def get_backend(mode, distraction_dir):
    from src.pipeline.observe import RealBackend

    config = load_config()
    if distraction_dir:
        config["distraction_model_dir"] = distraction_dir
    else:
        config.pop("distraction_model_dir", None)
    return RealBackend(ROOT, config, mode)


def sidebar_model_choice():
    box = st.sidebar.expander("Advanced")
    choice = box.radio(
        "Distraction classifier for uploads (samples pick their own)",
        ["Fine-tuned (frontal dashcam, default)", "Original (State Farm side view)"],
        help="Both were tested; see Results and limits.",
    )
    default = load_config().get("distraction_model_dir")
    return default if choice.startswith("Fine-tuned") else None


def run_pipeline(source, config, distraction_dir, max_seconds=None, label="Analyzing"):
    from src.pipeline.cli import IMAGE_SUFFIXES, analyze

    is_image = Path(source).suffix.lower() in IMAGE_SUFFIXES
    backend = get_backend("image" if is_image else "video", distraction_dir)
    out = ROOT / "results/app_runs" / f"{time.strftime('%Y%m%d-%H%M%S')}_{Path(source).stem}"
    bar = st.progress(0.0, text=f"{label}... starting")
    started = time.time()

    def tick(fraction):
        fraction = min(1.0, fraction)
        left = (
            f"about {int((time.time() - started) * (1 - fraction) / fraction)} s left"
            if fraction > 0.05 and fraction < 1.0
            else ("done" if fraction >= 1.0 else "estimating time left")
        )
        bar.progress(fraction, text=f"{label}... {int(100 * fraction)}% ({left})")

    result = analyze(source, out, config, backend=backend, max_seconds=max_seconds or None, progress=tick)
    bar.empty()
    return result, out


@st.dialog("Processing", width="large", dismissible=False)
def processing_dialog(title, job):
    """A centered window that stays on screen while the clip is processed, then closes itself."""
    st.markdown(f"### {title}")
    st.caption(
        "Running on this computer. The first clip also loads the models (about 15 s). "
        "A 30 s video takes about 30 s."
    )
    job()
    st.rerun()


def _bars(scores):
    return pd.DataFrame({"score": list(scores.values())}, index=list(scores.keys()))


def show_media(out, summary):
    annotated = out / summary["annotated"]
    if annotated.suffix.lower() in (".jpg", ".png"):
        st.image(str(annotated), caption="Annotated result", width="stretch")
    else:
        st.video(annotated.read_bytes())


def section_moment(result, key):
    """Scores for one moment of the clip (a slider picks the moment for videos)."""
    rows, summary = result.rows, result.summary
    if summary["kind"] == "image" or len(rows) == 1:
        sample = rows[0]
    else:
        times = [round(r["t"], 2) for r in rows]
        t = st.select_slider("Time (s)", options=times, value=times[0], key=f"{key}_t")
        sample = rows[times.index(t)]
    d = frame_detail(sample)
    a, b, c = st.columns([2, 2, 2])
    with a:
        if d["distraction_is_rule"]:
            st.markdown(f"**Distraction: {d['distraction_label']}** (rule on head angle, no model score)")
        else:
            st.markdown(f"**Distraction: {d['distraction_label']}** (score {100 * d['distraction_score']:.0f}%)")
        if not d["reliable"]:
            st.warning("Uncertain: the classifier's guess has no object evidence behind it.")
        st.caption("Evidence: " + ", ".join(d["evidence"]))
        st.bar_chart(_bars(d["distraction_scores"]), height=200)
    with b:
        st.markdown(f"**Drowsiness: {d['drowsiness_label']}**")
        if d["face_found"]:
            st.progress(float(d["eye_closed_score"]), text=f"eyes-closed score {100 * d['eye_closed_score']:.0f}% (alert above 87%)")
            st.progress(float(d["yawn_score"]), text=f"yawn score {100 * d['yawn_score']:.0f}% (alert above 50%)")
        else:
            st.info("No face found in this sample, so drowsiness is Unknown (never guessed).")
    with c:
        if d["face_found"]:
            st.markdown("**Face measurements**")
            st.write(
                f"Eye openness (EAR) {d['ear']:.2f}  \nMouth openness (MAR) {d['mar']:.2f}  \n"
                f"Head pitch {d['pitch']:+.0f} deg  \nHead yaw {d['yaw']:+.0f} deg"
            )


def section_alerts(alerts):
    if alerts:
        st.dataframe(pd.DataFrame(alerts_table(alerts)), width="stretch", hide_index=True)
    else:
        st.write("No alerts were raised.")


def section_timeline(result, config):
    if result.summary["kind"] == "image":
        st.write("A single photo has no timeline.")
        return
    fig = timeline_figure(result.rows, result.summary["alerts"], config.get("rules", {}))
    if fig is not None:
        st.pyplot(fig)
        st.caption("Coloured strips are labels over time, dashed lines are the alert thresholds, red bands are alerts.")


def section_summary(result):
    stats = summarize(result.rows, result.summary["alerts"])
    summary = result.summary
    s1, s2, s3 = st.columns(3)
    s1.markdown("**Distraction labels (share of samples)**")
    s1.dataframe(pd.DataFrame({"%": stats["distraction_shares"]}).round(1), width="stretch")
    s2.markdown("**Drowsiness labels (share of samples)**")
    s2.dataframe(pd.DataFrame({"%": stats["drowsiness_shares"]}).round(1), width="stretch")
    s3.markdown("**Run details**")
    s3.write(
        f"Samples processed: {stats['samples']}  \nClip length: {stats['duration_s']:.1f} s  \n"
        f"Face found: {stats['face_found_pct']:.0f}% of samples  \n"
        f"Speed per sample (CPU): median {stats['latency_ms_p50']:.0f} ms, 95th pct {stats['latency_ms_p95']:.0f} ms  \n"
        f"Total time: {summary['wall_seconds']:.1f} s"
        + ("  \nFrame rate missing in file, 25 fps assumed" if summary.get("fps_assumed") else "")
    )


def section_limits_and_downloads(result, out, config, key):
    summary = result.summary
    st.info(LIMITS)
    with st.expander("Model and settings used"):
        st.json({"distraction_model": config.get("distraction_model_dir", "original State Farm ResNet18"),
                 "settings": {k: config[k] for k in ("inference_fps", "rules", "fusion", "yawn_min_confidence",
                                                      "drowsiness_evidence", "yawn_evidence", "yawn_first",
                                                      "no_alert_labels") if k in config}})
    d1, d2, d3 = st.columns(3)
    d1.download_button("Download summary.json", (out / "summary.json").read_bytes(), "summary.json", key=f"{key}_dl1")
    d2.download_button("Download alert log", (out / "events.jsonl").read_bytes(), "events.jsonl", key=f"{key}_dl2")
    d3.download_button("Download annotated result", (out / summary["annotated"]).read_bytes(),
                       summary["annotated"], key=f"{key}_dl3")


def render_details(result, out, config, key):
    """Everything behind the Details button (scores per moment, timeline, tables, downloads)."""
    st.subheader("Scores for one moment")
    section_moment(result, key)
    st.subheader("Alerts")
    section_alerts(result.summary["alerts"])
    if result.summary["kind"] != "image":
        st.subheader("Timeline")
        section_timeline(result, config)
    st.subheader("Summary")
    section_summary(result)
    section_limits_and_downloads(result, out, config, key)


def render_run(result, out, config, key, details_open=False, applicable=True):
    """Option B: the big view first, everything else behind a Details button."""
    ui.render_headline(result, out, applicable)
    with st.expander("Details: scores, timeline, tables, downloads", expanded=details_open):
        render_details(result, out, config, key)


# ------------------------------------------------------------------ page 1: analyze a clip


def distraction_applicable(sample):
    """The distraction head was only trained on frontal-dashcam and State Farm views, so clips from
    the YawDD mirror camera are shown for drowsiness only."""
    return not (sample and sample["source"].startswith("YawDD"))


def load_samples():
    manifest = ROOT / "demo_samples/manifest.json"
    if not manifest.is_file():
        return []
    order = {"works": 0, "limit": 1}
    return sorted(json.loads(manifest.read_text()), key=lambda x: (order.get(x["category"], 2), x["kind"] != "video", x["id"]))


def page_presentation(distraction_dir):
    ui.header()
    config = load_config()
    if distraction_dir:
        config["distraction_model_dir"] = distraction_dir
    else:
        config.pop("distraction_model_dir", None)

    samples = load_samples()
    by_id = {x["id"]: x for x in samples}
    chosen = st.session_state.get("chosen")
    selected_id = chosen["id"] if chosen and chosen["type"] == "sample" else None

    has_photos = any(x["kind"] == "photo" for x in samples)
    if has_photos:
        tab_videos, tab_photos, tab_upload = st.tabs(["Videos", "Photos", "Upload your own"])
    else:
        tab_videos, tab_upload = st.tabs(["Videos", "Upload your own"])
    clicked = None
    with tab_videos:
        clicked = ui.sample_grid([x for x in samples if x["kind"] == "video"], "v", selected_id) or clicked
    if has_photos:
        with tab_photos:
            clicked = ui.sample_grid([x for x in samples if x["kind"] == "photo"], "p", selected_id) or clicked
    with tab_upload:
        up = st.file_uploader("Image or video", type=IMAGE_TYPES + VIDEO_TYPES)
        if up is not None and up.file_id != st.session_state.get("upload_seen"):
            st.session_state["upload_seen"] = up.file_id
            tmp = Path(tempfile.mkdtemp()) / up.name
            tmp.write_bytes(up.getbuffer())
            st.session_state["chosen"] = {"type": "upload", "path": str(tmp), "name": up.name}
            st.rerun()
    if clicked:
        st.session_state["chosen"] = {"type": "sample", "id": clicked}
        st.rerun()

    source, sample_model, sample = None, None, None
    if chosen and chosen["type"] == "sample" and chosen["id"] in by_id:
        sample = by_id[chosen["id"]]
        source, sample_model = ROOT / "demo_samples" / sample["file"], sample["model"]
        st.markdown(f'<p class="picked">Selected: <b>{sample["title"]}</b> ({sample["source"].split(",")[0]})</p>', unsafe_allow_html=True)
        with st.expander("Presenter notes (collapsed; only you open this)"):
            st.markdown(
                f"{sample['description']}\n\n"
                f"{sample['held_out']}\n\n"
                f"**Expected:** {sample['expected']}\n\n"
                f"**When tested:** {sample['observed']}"
            )
            if sample["category"] == "limit":
                st.info("A camera angle the model was not trained on; a wrong result is expected.")
    elif chosen and chosen["type"] == "upload":
        source = Path(chosen["path"])
        st.markdown(f'<p class="picked">Selected: <b>{chosen["name"]}</b> (your upload)</p>', unsafe_allow_html=True)
    else:
        st.markdown('<p class="picked">Choose a sample above, or upload your own clip.</p>', unsafe_allow_html=True)

    with st.expander("Options"):
        max_seconds = st.slider("Only process the first N seconds (0 = whole video)", 0, 300, 60, 10)
    if st.button("Analyze", type="primary", disabled=source is None):
        use_model = sample_model or distraction_dir
        run_config = {**config, "distraction_model_dir": use_model} if use_model else {k: v for k, v in config.items() if k != "distraction_model_dir"}

        def job():
            result, out = run_pipeline(source, run_config, use_model, max_seconds, "Analyzing")
            st.session_state["last_run"] = {"result": result, "out": out, "config": run_config, "name": Path(source).name,
                                            "applicable": distraction_applicable(sample)}
            st.session_state["scroll_pending"] = True

        processing_dialog(f"Analyzing {Path(source).name}", job)
    run = st.session_state.get("last_run")
    if run:
        st.markdown("---")
        render_run(run["result"], run["out"], run["config"], key="analyze", applicable=run.get("applicable", True))
        if st.session_state.pop("scroll_pending", False):
            ui.scroll_to_results()


# ------------------------------------------------------------------ router

ui.inject_css()
page = st.sidebar.radio("Page", ["Analyze a clip", "Labeled test clips", "Results and limits"])
distraction_choice = sidebar_model_choice()
if page == "Analyze a clip":
    page_presentation(distraction_choice)
elif page == "Labeled test clips":
    page_labeled()
else:
    page_results()
