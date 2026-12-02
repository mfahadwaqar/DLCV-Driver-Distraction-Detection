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
    st.sidebar.header("Settings")
    choice = st.sidebar.radio(
        "Distraction model",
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

    tab_videos, tab_photos, tab_upload = st.tabs(["Videos", "Photos", "Upload your own"])
    clicked = None
    with tab_videos:
        clicked = ui.sample_grid([x for x in samples if x["kind"] == "video"], "v", selected_id) or clicked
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


# ------------------------------------------------------------------ layouts A and C (for comparing designs)


def selection_info(samples):
    """What is currently chosen (a sample or an upload), or None."""
    by_id = {x["id"]: x for x in samples}
    chosen = st.session_state.get("chosen")
    if chosen and chosen["type"] == "sample" and chosen["id"] in by_id:
        s = by_id[chosen["id"]]
        return {"source": ROOT / "demo_samples" / s["file"], "model": s["model"], "title": s["title"],
                "origin": s["source"].split(",")[0], "sample": s}
    if chosen and chosen["type"] == "upload":
        return {"source": Path(chosen["path"]), "model": None, "title": chosen["name"], "origin": "your upload", "sample": None}
    return None


def upload_widget(key):
    up = st.file_uploader("Image or video", type=IMAGE_TYPES + VIDEO_TYPES, key=key)
    if up is not None and up.file_id != st.session_state.get("upload_seen"):
        st.session_state["upload_seen"] = up.file_id
        tmp = Path(tempfile.mkdtemp()) / up.name
        tmp.write_bytes(up.getbuffer())
        st.session_state["chosen"] = {"type": "upload", "path": str(tmp), "name": up.name}
        st.rerun()


def start_run(info, distraction_dir, max_seconds=60):
    config = load_config()
    use_model = info["model"] or distraction_dir
    run_config = {**config, "distraction_model_dir": use_model} if use_model else {k: v for k, v in config.items() if k != "distraction_model_dir"}
    source = info["source"]

    def job():
        result, out = run_pipeline(source, run_config, use_model, max_seconds, "Analyzing")
        st.session_state["last_run"] = {"result": result, "out": out, "config": run_config, "name": Path(source).name,
                                        "applicable": distraction_applicable(info["sample"])}
        st.session_state["scroll_pending"] = True
        st.session_state["step"] = 3

    processing_dialog(f"Analyzing {Path(source).name}", job)


def selected_line(info):
    if info:
        st.markdown(f'<p class="picked">Selected: <b>{info["title"]}</b> ({info["origin"]})</p>', unsafe_allow_html=True)
        if info["sample"]:
            with st.expander("Presenter notes (collapsed; only you open this)"):
                s = info["sample"]
                st.markdown(f"{s['description']}\n\n{s['held_out']}\n\n**Expected:** {s['expected']}\n\n**When tested:** {s['observed']}")
    else:
        st.markdown('<p class="picked">Choose a sample, or upload your own clip.</p>', unsafe_allow_html=True)


def page_cockpit(distraction_dir):
    """Option A: everything on one screen, a compact thumbnail strip on top."""
    ui.header()
    samples = load_samples()
    chosen = st.session_state.get("chosen")
    selected_id = chosen["id"] if chosen and chosen["type"] == "sample" else None
    t1, t2, t3 = st.tabs(["Videos", "Photos", "Upload your own"])
    clicked = None
    with t1:
        clicked = ui.sample_strip([x for x in samples if x["kind"] == "video"], "av", selected_id) or clicked
    with t2:
        clicked = ui.sample_strip([x for x in samples if x["kind"] == "photo"], "ap", selected_id) or clicked
    with t3:
        upload_widget("a_upload")
    if clicked:
        st.session_state["chosen"] = {"type": "sample", "id": clicked}
        st.rerun()
    info = selection_info(samples)
    left, right = st.columns([5, 1])
    with left:
        selected_line(info)
    with right:
        go = st.button("Analyze", type="primary", disabled=info is None, width="stretch", key="a_go")
    if go:
        start_run(info, distraction_dir)
    run = st.session_state.get("last_run")
    if run:
        st.markdown("---")
        ui.render_cockpit(run["result"], run["out"], run.get("applicable", True))
        if run["result"].summary["kind"] != "image":
            st.markdown("**Timeline**")
            section_timeline(run["result"], run["config"])
        with st.expander("Details: scores, tables, downloads"):
            st.subheader("Scores for one moment")
            section_moment(run["result"], "cockpit")
            st.subheader("Summary")
            section_summary(run["result"])
            section_limits_and_downloads(run["result"], run["out"], run["config"], "cockpit")
        if st.session_state.pop("scroll_pending", False):
            ui.scroll_to_results()


def page_steps(distraction_dir):
    """Option C: pick, analyze, review. One thing at a time, tabs for depth."""
    ui.header()
    run = st.session_state.get("last_run")
    step = st.session_state.get("step", 1)
    if step == 3 and not run:
        step = 1
    ui.stepper(step)
    samples = load_samples()
    if step == 1:
        chosen = st.session_state.get("chosen")
        selected_id = chosen["id"] if chosen and chosen["type"] == "sample" else None
        t1, t2, t3 = st.tabs(["Videos", "Photos", "Upload your own"])
        clicked = None
        with t1:
            clicked = ui.sample_grid([x for x in samples if x["kind"] == "video"], "cv", selected_id) or clicked
        with t2:
            clicked = ui.sample_grid([x for x in samples if x["kind"] == "photo"], "cp", selected_id) or clicked
        with t3:
            upload_widget("c_upload")
        if clicked:
            st.session_state["chosen"] = {"type": "sample", "id": clicked}
            st.rerun()
        info = selection_info(samples)
        selected_line(info)
        c1, c2 = st.columns([1, 1])
        with c1:
            if st.button("Next: analyze", type="primary", disabled=info is None, width="stretch", key="c_go"):
                start_run(info, distraction_dir)
        with c2:
            if run and st.button("Back to the last result", width="stretch", key="c_back"):
                st.session_state["step"] = 3
                st.rerun()
    else:
        if st.button("Pick another clip", key="c_again"):
            st.session_state["step"] = 1
            st.rerun()
        tab_overview, tab_timeline, tab_scores, tab_metrics = st.tabs(["Overview", "Timeline", "Scores", "Metrics"])
        with tab_overview:
            ui.render_headline(run["result"], run["out"], run.get("applicable", True))
        with tab_timeline:
            section_timeline(run["result"], run["config"])
            st.subheader("Alerts")
            section_alerts(run["result"].summary["alerts"])
        with tab_scores:
            section_moment(run["result"], "steps")
        with tab_metrics:
            section_summary(run["result"])
            section_limits_and_downloads(run["result"], run["out"], run["config"], "steps")


def page_analyze(distraction_dir, layout):
    if layout.startswith("A"):
        page_cockpit(distraction_dir)
    elif layout.startswith("C"):
        page_steps(distraction_dir)
    else:
        page_presentation(distraction_dir)


# ------------------------------------------------------------------ page 2: labeled clips


def labeled_scores(kind, rows, window_s, rec_info):
    """Metrics B: compare the pipeline with ground-truth labels for the processed window."""
    from src.eval import dmd_events as ev
    from src.eval import dmd_run as dr
    from src.eval import system_tests as stt

    config = load_config(2.0)
    times = [r["t"] for r in rows]
    out = {}
    if kind == "yawdd":
        info = rec_info
        idx = [round(t * info["fps"]) for t in times]
        keep = [i for i, k in enumerate(idx) if k in info["gt"]]
        gt = ["Yawn" if info["gt"][idx[i]] == 1 else "No yawn" for i in keep]
        intervals = [iv for iv in stt.gt_intervals(info["gt"], info["fps"]) if iv[1] < times[-1]]
        for method in ("b1", "cnn", "proposed"):
            pred_all = stt.yawn_predictions(rows, method, config)
            pred = [pred_all[i] for i in keep]
            if method == "proposed":
                alerts = [a for a in dr.proposed_alerts(rows, "drowsiness", False) if a["label"] == "Yawning"]
            else:
                labels = ["Yawning" if p == "Yawn" else "Alert" for p in pred_all]
                alerts = [a for a in dr.offline_alerts(times, labels, config["alerts"]["drowsiness"]) if a["label"] == "Yawning"]
            out[method] = (ev.stream_metrics(gt, pred), ev.event_metrics(alerts, intervals, times[-1]))
        return out, {"b1": "Mouth-opening rule", "cnn": "Trained yawn model", "proposed": "Full pipeline"}
    rec = rec_info
    intervals = ev.load_intervals(rec.annotation)
    streams = {"drowsiness": ("b1", "proposed"), "action": ("b2", "proposed"), "gaze": ("b1",)}
    wanted = ("drowsiness",) if kind == "drowsiness" else ("action", "gaze")
    names = {"b1": "Landmark rules (baseline)", "b2": "Plain classifier (baseline)", "proposed": "Full pipeline"}
    for stream in wanted:
        gt = ev.frame_labels(intervals, times, stream)
        mapped = []
        for i in intervals:
            lab = ev.to_project_label(i.label, stream)
            if lab in dr.ALERTABLE.get(stream, set()) and i.start_s < times[-1]:
                mapped.append((lab, i.start_s, i.end_s))
        for method in streams[stream]:
            pred = dr.stream_predictions(rows, stream, method)
            metrics = ev.stream_metrics(gt, pred)
            events = None
            if stream != "gaze":
                head = "drowsiness" if stream == "drowsiness" else "distraction"
                alerts = dr.proposed_alerts(rows, head, False) if method == "proposed" else dr.offline_alerts(times, pred, config["alerts"][head])
                alerts = [a for a in alerts if a["label"] in dr.ALERTABLE[stream]]
                events = ev.event_metrics(alerts, mapped, times[-1])
            out[(stream, method)] = (metrics, events)
    return out, names


def show_metric_block(title, metrics, events):
    st.markdown(f"**{title}**")
    c1, c2, c3 = st.columns(3)
    c1.metric("Macro-F1", "n/a" if metrics["macro_f1"] is None else f"{metrics['macro_f1']:.3f}")
    c2.metric("Accuracy", "n/a" if metrics["accuracy"] is None else f"{metrics['accuracy']:.3f}")
    c3.metric("Samples scored", f"{metrics['scored']} of {metrics['n']}")
    if metrics["per_class_f1"]:
        st.dataframe(pd.DataFrame({"F1": metrics["per_class_f1"]}).round(3), width="stretch")
    if metrics["confusion"]:
        st.caption("Confusion matrix (rows = true label, columns = predicted)")
        st.dataframe(pd.DataFrame(metrics["confusion"]).fillna(0).astype(int), width="stretch")
    if events and events["events"]:
        e1, e2, e3 = st.columns(3)
        e1.metric("Events caught", f"{events['detected']} of {events['events']}")
        e2.metric("Median time to alert", "n/a" if events["median_time_to_alert_s"] is None else f"{events['median_time_to_alert_s']:.1f} s")
        e3.metric("False alerts / hour", "n/a" if events["false_alerts_per_hour"] is None else f"{events['false_alerts_per_hour']:.0f}")
    elif events is not None:
        st.caption("No ground-truth events of this kind in the processed window.")


def page_labeled():
    st.title("Labeled test clips")
    st.write(
        "These recordings come with ground-truth labels, so accuracy can be computed. "
        "Only the first part of each recording is processed, so the numbers are small-sample; "
        "the full results are on the Results and limits page."
    )
    from src.eval import dmd_run as dr
    from src.eval import system_tests as stt

    dataset = st.selectbox("Dataset", ["DMD drowsiness (frontal camera)", "DMD distraction (frontal camera)", "YawDD yawning (mirror camera)"])
    if dataset.startswith("YawDD"):
        recs = stt.yawdd_recordings()
        name = st.selectbox("Recording (held-out drivers)", sorted(recs))
        source, info, kind, driver = recs[name]["video"], recs[name], "yawdd", None
    else:
        kind = "drowsiness" if "drowsiness" in dataset else "distraction"
        found = [r for s in ("test", "dev") for r in dr.discover(s, kinds=(kind,), distraction_view="face")]
        label = {r.key: r for r in found}
        key = st.selectbox("Recording", list(label), format_func=lambda k: f"{k}  ({'DEV driver, thresholds tuned here' if label[k].driver == 'gA/1' else 'unseen driver'})")
        info, driver = label[key], label[key].driver
        source = info.video
    start_note = "The first N seconds are processed."
    max_seconds = st.slider("Seconds to process", 20, 180, 60, 10, help=start_note)

    distraction_dir = None
    if kind == "distraction":
        fold = ROOT / f"results/dmd_kaggle/dmd_finetune/sf50_{driver.replace('/', '-')}/model"
        distraction_dir = str(fold.relative_to(ROOT))
        st.info(f"Honest evaluation: this clip uses the model that was **not** trained on driver {driver} "
                f"(`{distraction_dir}`), the same fold model as the reported results.")
    else:
        distraction_dir = load_config().get("distraction_model_dir")

    if st.button("Run and score", type="primary"):
        def job():
            result, out = run_pipeline(source, load_config(2.0), distraction_dir, max_seconds, "Analyzing")
            scores, names = labeled_scores(kind, result.rows, max_seconds, info)
            st.session_state["labeled_run"] = {"result": result, "out": out, "scores": scores, "names": names, "kind": kind,
                                               "config": {**load_config(2.0), **({"distraction_model_dir": distraction_dir} if distraction_dir else {})}}

        processing_dialog(f"Analyzing and scoring {Path(source).name}", job)
    run = st.session_state.get("labeled_run")
    if run:
        st.subheader("Scores against ground truth")
        for key, (metrics, events) in run["scores"].items():
            if isinstance(key, tuple):
                title = f"{key[0]} stream: {run['names'][key[1]]}"
            else:
                title = run["names"][key]
            show_metric_block(title, metrics, events)
        st.divider()
        st.subheader("The run itself")
        render_run(run["result"], run["out"], run["config"], key="labeled", details_open=True)


# ------------------------------------------------------------------ page 3: results


def read_text(path):
    p = ROOT / path
    return p.read_text(encoding="utf-8") if p.is_file() else f"(missing: {path})"


def latest(pattern):
    found = sorted((ROOT / "results/testing").glob(pattern))
    return found[-1] if found else None


def page_results():
    st.title("Results and limits")
    st.write("Held-out test results saved by the project's tests (T1 to T5), plus the full written results.")
    tabs = st.tabs(["Headline", "Full results", "Test log", "Stress test (T5)", "YawDD videos (T4)"])
    with tabs[0]:
        st.markdown("**Frozen models re-tested on their held-out test sets (T1)**")
        t1 = latest("final_*/T0_T1_summary.json")
        if t1:
            data = json.loads(t1.read_text())["T1"]
            st.dataframe(pd.DataFrame(
                [{"Test": k, "Images": v["images"], "Macro-F1": round(v["macro_f1_new"], 4), "Accuracy": round(v["accuracy_new"], 4),
                  "Same as original run": v["predictions_differing"] == 0} for k, v in data.items()]), hide_index=True)
        st.markdown("**Distraction on two other held-out sets (T2, T3)**")
        base = latest("t2t3_*")
        if base:
            rows = []
            for name, label in (("state_farm_original", "State Farm test, original model"), ("state_farm_finetuned", "State Farm test, fine-tuned model"),
                                ("3mdad_original", "3MDAD test (new cameras), original model"), ("3mdad_finetuned", "3MDAD test (new cameras), fine-tuned model")):
                f = base / name / "summary.json"
                if f.is_file():
                    s = json.loads(f.read_text())
                    rows.append({"Test": label, "Images": s["n"], "Macro-F1": round(s["macro_f1"], 3), "Accuracy": round(s["accuracy"], 3)})
            st.dataframe(pd.DataFrame(rows), hide_index=True)
        st.markdown("**Reading this:** drowsiness (yawning, eyes closed) transfers well; distraction works on the camera views it was trained on and fails on a new one.")
        st.info(LIMITS)
    with tabs[1]:
        st.markdown(read_text("docs/FINAL_RESULTS.md"))
    with tabs[2]:
        st.markdown(read_text("docs/TEST_LOG.md"))
    with tabs[3]:
        d = latest("t5_stress_*")
        st.markdown((d / "report.md").read_text() if d else "(not run)")
    with tabs[4]:
        d = latest("t4_yawdd_*")
        st.markdown((d / "report.md").read_text() if d else "(not run)")


# ------------------------------------------------------------------ router

ui.inject_css()
page = st.sidebar.radio("Page", ["Analyze a clip", "Labeled test clips", "Results and limits"])
layout_choice = st.sidebar.radio("Layout (compare designs)", ["B  Presentation", "A  Cockpit", "C  Three steps"])
distraction_choice = sidebar_model_choice()
if page == "Analyze a clip":
    page_analyze(distraction_choice, layout_choice)
elif page == "Labeled test clips":
    page_labeled()
else:
    page_results()
