"""Web interface for the SER toolkit.   Run with:  python -m ser ui"""
import io
import json
import sys
import tempfile
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ser import app as batch                                                   # noqa: E402
from ser.config import REPORTS_DIR                                             # noqa: E402
from ser.predict import MODELS, EmotionPredictor, available_models, default_model  # noqa: E402
from ser.streaming import LiveServer                                           # noqa: E402

st.set_page_config(page_title="Speech Emotion Recognition", page_icon="🎙️", layout="wide",
                   initial_sidebar_state="collapsed")

# ----------------------------------------------------------------------------------------- look & feel
# One colour per emotion (tuned for a dark background), used everywhere: waveform, charts, chips, table.
EMO_COLOR = {"neutral": "#A3B1C2", "calm": "#6CC5BE", "happy": "#F5C451", "surprised": "#F08BC0",
             "sad": "#5B8DEF", "fearful": "#A68BF0", "angry": "#F06A5E", "disgust": "#5CC293"}
EMO_ICON = {"neutral": "😐", "calm": "😌", "happy": "😊", "surprised": "😮", "sad": "😢",
            "fearful": "😨", "angry": "😠", "disgust": "🤢"}
CORPUS_NAME = {"cremad": "CREMA-D", "emodb": "EmoDB", "emozionalmente": "Emozionalmente", "meld": "MELD",
               "ravdess": "RAVDESS", "tess": "TESS", "iemocap": "IEMOCAP", "msppodcast": "MSP-Podcast",
               "savee": "SAVEE"}
MINT = "#8FD8B8"

# Starfield + glow + faint grid background, mono "eyebrow" labels, thin-bordered glass cards, mint pills.
# System fonts only: the app works offline and loads nothing from the internet.
st.markdown(f"""
<style>
  :root {{ --mint: {MINT}; --line: rgba(255,255,255,.08); --muted: #8C9895;
          --mono: ui-monospace, "SF Mono", Menlo, monospace; }}
  [data-testid="stAppViewContainer"] {{
    background:
      radial-gradient(ellipse 55% 38% at 22% -6%, rgba(70,190,150,.20), transparent 70%),
      radial-gradient(ellipse 35% 28% at 88% 4%, rgba(140,110,240,.13), transparent 70%),
      radial-gradient(1px 1px at 37px 51px, rgba(255,255,255,.55), transparent),
      radial-gradient(1px 1px at 211px 143px, rgba(255,255,255,.35), transparent),
      radial-gradient(1.5px 1.5px at 301px 27px, rgba(255,255,255,.45), transparent),
      radial-gradient(1px 1px at 123px 233px, rgba(255,255,255,.30), transparent),
      linear-gradient(rgba(255,255,255,.022) 1px, transparent 1px),
      linear-gradient(90deg, rgba(255,255,255,.022) 1px, transparent 1px),
      #070B0C;
    background-size: auto, auto, 340px 290px, 340px 290px, 340px 290px, 340px 290px, 72px 72px, 72px 72px, auto;
  }}
  [data-testid="stHeader"] {{ background: transparent; }}
  [data-testid="stSidebar"], [data-testid="collapsedControl"], [data-testid="stSidebarCollapsedControl"] {{ display: none; }}
  footer {{ visibility: hidden; }}
  .block-container {{ max-width: 1120px; padding-top: 2.4rem; padding-bottom: 5rem; }}
  h1, h2, h3, h4 {{ letter-spacing: -0.025em; font-weight: 650; }}

  .eyebrow {{ font-family: var(--mono); text-transform: uppercase; letter-spacing: .14em; font-size: .72rem;
             color: var(--mint); margin-bottom: .35rem; }}
  .hero h1 {{ font-size: 3.6rem; line-height: 1.02; margin: .2rem 0 1rem; font-weight: 700; letter-spacing: -0.035em;
             background: linear-gradient(92deg, #F3F7F5 40%, #9FDCC2 75%, #B7A6F5); -webkit-background-clip: text;
             background-clip: text; color: transparent; padding-bottom: .1rem; }}
  .lead {{ color: #B9C3C0; font-size: 1.06rem; line-height: 1.6; max-width: 36rem; }}
  .pills {{ display: flex; flex-wrap: wrap; gap: 8px; margin-top: 1.1rem; }}
  .pill {{ border: 1px solid var(--line); border-radius: 999px; padding: 5px 13px; font-size: .82rem; color: #C9D2CF;
          background: rgba(255,255,255,.025); }}
  .pill.mint {{ background: rgba(143,216,184,.10); border-color: rgba(143,216,184,.25); color: var(--mint); }}
  .muted {{ color: var(--muted); font-size: .9rem; line-height: 1.55; }}

  /* waveform: one bar per slice of the palette, breathing like a voice */
  .wave {{ display: flex; align-items: center; gap: 4px; height: 74px; margin: 2.2rem 0 1.6rem;
          mask-image: linear-gradient(90deg, transparent, #000 10%, #000 90%, transparent);
          -webkit-mask-image: linear-gradient(90deg, transparent, #000 10%, #000 90%, transparent); }}
  .wave span {{ flex: 1; border-radius: 3px; opacity: .85; animation: talk 1.5s ease-in-out infinite alternate;
               transform-origin: center; }}
  @keyframes talk {{ from {{ transform: scaleY(.25); }} to {{ transform: scaleY(1); }} }}
  @media (prefers-reduced-motion: reduce) {{ .wave span {{ animation: none; }} }}

  /* glass cards: bordered containers, metrics, expanders */
  [data-testid="stVerticalBlockBorderWrapper"]:has(> div > [data-testid="stVerticalBlock"]) {{ border-radius: 18px; }}
  div[data-testid="stVerticalBlockBorderWrapper"] {{ border-color: var(--line) !important; }}
  [data-testid="stMetric"] {{ background: rgba(255,255,255,.03); border: 1px solid var(--line); border-radius: 16px;
                             padding: 16px 18px; }}
  [data-testid="stMetricLabel"] p {{ font-family: var(--mono); text-transform: uppercase; letter-spacing: .1em;
                                    font-size: .68rem; color: var(--muted); }}
  [data-testid="stMetricValue"] {{ font-size: 1.75rem; font-weight: 650; }}
  [data-testid="stMetricValue"] > div {{ overflow: visible; text-overflow: clip; }}
  [data-testid="stExpander"] details {{ border-color: var(--line); border-radius: 14px; background: rgba(255,255,255,.015); }}
  [data-testid="stFileUploaderDropzone"] {{ border: 1px dashed rgba(143,216,184,.35); border-radius: 18px;
                                           background: rgba(143,216,184,.04); padding: 1.6rem; }}

  /* buttons: mint pills like the reference */
  button[kind="primary"] {{ border-radius: 999px; padding: .5rem 1.6rem; color: #08110E !important; font-weight: 600;
                           border: none; box-shadow: 0 0 0 1px rgba(143,216,184,.3), 0 6px 24px rgba(143,216,184,.18); }}
  button[kind="secondary"], [data-testid="stDownloadButton"] button {{ border-radius: 999px; border-color: var(--line); }}

  /* section switcher: the main-area radio drawn as a segmented control */
  .main div[data-testid="stRadio"] div[role="radiogroup"],
  [data-testid="stMain"] div[data-testid="stRadio"] div[role="radiogroup"] {{
      background: rgba(255,255,255,.03); border: 1px solid var(--line); padding: 4px; border-radius: 999px;
      gap: 2px; display: inline-flex; }}
  .main div[data-testid="stRadio"] label, [data-testid="stMain"] div[data-testid="stRadio"] label {{
      padding: 7px 20px; margin: 0; border-radius: 999px; cursor: pointer; transition: background .2s; }}
  .main div[data-testid="stRadio"] label > div:first-child,
  [data-testid="stMain"] div[data-testid="stRadio"] label > div:first-child {{ display: none; }}
  .main div[data-testid="stRadio"] label:has(input:checked),
  [data-testid="stMain"] div[data-testid="stRadio"] label:has(input:checked) {{ background: rgba(143,216,184,.14); }}
  .main div[data-testid="stRadio"] label:has(input:checked) p,
  [data-testid="stMain"] div[data-testid="stRadio"] label:has(input:checked) p {{ color: var(--mint); font-weight: 600; }}

  /* model card */
  .kv {{ display: flex; justify-content: space-between; padding: 9px 0; border-bottom: 1px solid var(--line);
        font-size: .88rem; }}
  .kv span:first-child {{ color: var(--muted); }}
  .chip {{ display: inline-block; padding: 3px 10px; margin: 0 5px 7px 0; border-radius: 999px; font-size: .78rem;
          border: 1px solid; }}

  /* "how it works" steps, like a timeline */
  .step {{ border-top: 1px solid var(--line); padding-top: .9rem; }}
  .step.on {{ border-top: 2px solid var(--mint); }}
  .step .n {{ font-family: var(--mono); color: var(--mint); font-size: .76rem; letter-spacing: .08em; }}
  .step b {{ display: block; margin: .35rem 0 .25rem; font-size: 1.02rem; }}
  .step p {{ color: var(--muted); font-size: .88rem; line-height: 1.5; margin: 0; }}
  .section-title {{ font-size: 1.6rem; font-weight: 650; letter-spacing: -0.025em; margin: .2rem 0 .5rem; }}
</style>
""", unsafe_allow_html=True)


def html(s, where=st):
    where.markdown(s, unsafe_allow_html=True)


def eyebrow(text, where=st):
    html(f'<div class="eyebrow">{text}</div>', where)


def title(eb, text, where=st):
    html(f'<div class="eyebrow">{eb}</div><div class="section-title">{text}</div>', where)


@st.cache_resource
def get_predictor(name):
    return EmotionPredictor(name)


@st.cache_resource
def get_live_server():
    """One WebSocket server per app process, on a free port of 127.0.0.1 (this computer only)."""
    return LiveServer().start()


def live_page(template, cfg):
    """A live HTML page (app/<template>) with the shared client and its config inlined."""
    page = (ROOT / "app" / template).read_text()
    return (page.replace("__LIVE_CLIENT__", (ROOT / "app" / "live_client.js").read_text())
                .replace("__CONFIG__", json.dumps(cfg)))


def live_config(server, model, predictor, mode="utterance", max_utterance_s=4.0, hop_s=0.25, smoothing=0.0,
                window_s=2.0, **extra):
    """Settings of a live session. The defaults are the best configuration in scripts/eval_live.py."""
    server.register(model, predictor)                   # share the model already loaded by the page
    return {"ws_url": server.url, "model": model, "mode": mode, "max_utterance_s": max_utterance_s,
            "window_s": window_s, "hop_s": hop_s, "smoothing": smoothing,
            "emotions": list(predictor.emotions), "colors": EMO_COLOR, "icons": EMO_ICON, **extra}


def _load_json(rel):
    p = REPORTS_DIR / rel
    return json.loads(p.read_text()) if p.exists() else {}


@st.cache_data
def model_scores():
    """UAR on the RAVDESS test speakers (the one test set every model shares): clean and at SNR 10 dB."""
    out = {}
    a = _load_json("multicorpus/wavlm_noiseaug_results.json").get("noise_aug_head")
    if a:
        out["wavlm"] = a["noise_uar"]["ravdess_test"]
    c = _load_json("multicorpus/cnn_results.json")
    if c:
        out["cnn_combined"] = c["noise_uar"]["ravdess_test"]
    for k, v in _load_json("metrics.json").items():
        if "noise_uar" in v:
            out[k] = v["noise_uar"]
    return out


MODEL_INFO = {   # readable name, training data, RAVDESS-only baseline?
    "wavlm":        ("WavLM · noise-robust", "6 corpora · 32k clips", False),
    "cnn_combined": ("CNN from scratch", "6 corpora · 32k clips", False),
    "cnn":          ("CNN · RAVDESS baseline", "RAVDESS · 1.4k clips", True),
    "ensemble":     ("CNN + SVM · RAVDESS baseline", "RAVDESS · 1.4k clips", True),
    "classical":    ("SVM · RAVDESS baseline", "RAVDESS · 1.4k clips", True),
}
info = lambda m: MODEL_INFO.get(m, (m, MODELS[m][1], False))  # noqa: E731


def chips(emotions):
    return "".join(f'<span class="chip" style="color:{EMO_COLOR.get(e, "#ccc")};border-color:{EMO_COLOR.get(e, "#ccc")}55;'
                   f'background:{EMO_COLOR.get(e, "#ccc")}12">{EMO_ICON.get(e, "")}&nbsp;{e}</span>' for e in emotions)


def waveform(n=72):
    rng = np.random.default_rng(7)
    env = np.sin(np.linspace(0.15, np.pi - 0.15, n)) ** 0.7
    pal = ["neutral", "happy", "surprised", "angry", "fearful", "sad", "disgust", "neutral"]
    cols = [EMO_COLOR[pal[min(int(i / n * (len(pal) - 1)), len(pal) - 2)]] for i in range(n)]
    bars = "".join(f'<span style="height:{int(18 + 82 * e * (0.35 + 0.65 * rng.random()))}%;background:{c};'
                   f'animation-delay:-{rng.random() * 1.5:.2f}s;animation-duration:{1.1 + rng.random():.2f}s"></span>'
                   for e, c in zip(env, cols))
    return f'<div class="wave">{bars}</div>'


# ----------------------------------------------------------------------------------------- widget view
# http://localhost:8501/?view=widget[&model=wavlm][&autostart=1]: only the compact live bar (incoming signal +
# emotion of this instant), for a small window of its own. Opened from the Live tab or by the widget desktop app.
if st.query_params.get("view") == "widget":
    html("""<style>
      [data-testid="stHeader"], [data-testid="stToolbar"], [data-testid="stDecoration"],
      [data-testid="stStatusWidget"], footer { display: none !important; }
      [data-testid="stAppViewContainer"] { background: #F3EDE1 !important; }   /* around the widget's beige bar */
      [data-testid="stAppViewContainer"] p, [data-testid="stSpinner"] * { color: #3B2F27 !important; }
      .block-container { padding: 10px 10px 0 !important; max-width: none !important; }
      [data-testid="stVerticalBlock"] { gap: 0 !important; }
    </style>""")
    w_avail = available_models()
    w_model = st.query_params.get("model")
    w_model = w_model if w_model in w_avail else default_model()
    try:
        with st.spinner("Loading the model ..."):
            w_pred = get_predictor(w_model)
        w_server = get_live_server()
    except Exception as e:
        st.error(str(e)); st.stop()
    components.html(live_page("live_widget.html",
                              live_config(w_server, w_model, w_pred, autostart=st.query_params.get("autostart") == "1")),
                    height=100, scrolling=False)
    st.stop()


# ----------------------------------------------------------------------------------------- hero
avail = available_models()
if not avail:
    st.error("No trained model found in models/. See README."); st.stop()
default = default_model()
ordered = [default] + [m for m in avail if m != default]

left, right = st.columns([1.55, 1], gap="large")
with left:
    html("""<div class="hero">
      <div class="eyebrow">Speech Emotion Recognition · live &amp; batch</div>
      <h1>Hear the emotion<br>in every voice.</h1>
      <div class="lead">Speak into the microphone and see the emotion of every instant while you talk, or drop in
      recordings and whole study datasets. The model tells you which emotion it hears, how sure it is, and how
      the feeling moves over time.</div>
      <div class="pills"><span class="pill mint">● Live</span><span class="pill mint">7 emotions</span><span class="pill">24 h of speech · 6 corpora</span>
      <span class="pill">English · Italiano · Deutsch</span><span class="pill">🔒 Runs on this computer</span></div>
    </div>""")

with right:
    with st.container(border=True):
        eyebrow("Model")
        model_name = st.selectbox("Model", ordered, label_visibility="collapsed",
                                  format_func=lambda m: info(m)[0] + ("  ★" if m == default else ""))
        try:
            with st.spinner("Loading model ..."):
                predictor = get_predictor(model_name)
        except FileNotFoundError as e:
            st.error(str(e)); st.stop()
        sc = model_scores().get(model_name, {})
        rows = [("Trained on", info(model_name)[1]),
                ("Accuracy, clean audio", f"{sc['clean']:.0%}" if sc else "—"),
                ("Accuracy, noisy audio", f"{sc['10 dB']:.0%}" if sc else "—")]
        html("".join(f'<div class="kv"><span>{k}</span><span>{v}</span></div>' for k, v in rows))
        html(f'<div style="margin-top:.9rem">{chips(predictor.emotions)}</div>')
        st.caption("Balanced accuracy (UAR) on speakers never seen in training; noisy = background noise "
                   "at 10 dB SNR. " + ("Recommended model." if model_name == default else
                                       "Baseline kept for comparison."))

html(waveform())


# ----------------------------------------------------------------------------------------- results view
def emotion_bars(counts: pd.Series, height=230):
    d = counts.rename_axis("emotion").reset_index(name="n")
    scale = alt.Scale(domain=list(EMO_COLOR), range=list(EMO_COLOR.values()))
    bars = alt.Chart(d).mark_bar(cornerRadiusEnd=6, height=16).encode(
        y=alt.Y("emotion:N", sort=list(counts.index), title=None,
                axis=alt.Axis(labelFontSize=12, ticks=False, domain=False, labelPadding=10)),
        x=alt.X("n:Q", title=None, axis=None),
        color=alt.Color("emotion:N", scale=scale, legend=None), tooltip=["emotion", "n"])
    text = alt.Chart(d).mark_text(align="left", dx=8, color="#B9C3C0", fontSize=12).encode(
        y=alt.Y("emotion:N", sort=list(counts.index)), x="n:Q", text="n:Q")
    return (bars + text).properties(height=height, background="transparent").configure_view(strokeWidth=0)


def timeline_chart(tl: pd.DataFrame, emotions):
    d = tl.melt(id_vars="start_s", value_vars=[f"prob_{e}" for e in emotions], var_name="emotion", value_name="p")
    d["emotion"] = d.emotion.str.removeprefix("prob_")
    return alt.Chart(d).mark_area(interpolate="monotone", opacity=.92).encode(
        x=alt.X("start_s:Q", title="seconds", axis=alt.Axis(grid=False, tickCount=8)),
        y=alt.Y("p:Q", stack="normalize", title=None, axis=alt.Axis(format="%", grid=False, tickCount=4)),
        color=alt.Color("emotion:N", scale=alt.Scale(domain=list(emotions),
                                                      range=[EMO_COLOR.get(e, "#999") for e in emotions]),
                        legend=alt.Legend(orient="bottom", title=None, symbolType="circle")),
        tooltip=["start_s", "emotion", alt.Tooltip("p:Q", format=".0%")],
    ).properties(height=270, background="transparent").configure_view(strokeWidth=0)


def show_results(results: pd.DataFrame, timeline: pd.DataFrame, metrics, emotions, used):
    ok = results[results.status == "ok"]
    n_err = int((results.status != "ok").sum())
    top = ok.predicted_emotion.mode().iloc[0] if len(ok) else "-"

    st.write(""); st.write("")
    title("Results", f"{len(ok)} recordings heard · mostly "
          f'<span style="color:{EMO_COLOR.get(top, MINT)}">{EMO_ICON.get(top, "")} {top}</span>')
    k = st.columns(4)
    k[0].metric("Recordings", f"{len(results)}", f"{n_err} unreadable" if n_err else None, delta_color="off")
    k[1].metric("Most frequent", top)
    k[2].metric("Mean confidence", f"{ok.confidence.mean():.0%}" if len(ok) else "-")
    k[3].metric("Negative affect", f"{ok.negative_affect.mean():.2f}" if len(ok) else "-",
                help="Mean of p(sad) + p(fearful) + p(angry) + p(disgust). A screening-style proxy, not a "
                     "clinical measure.")
    if metrics:
        st.success(f"**Against your labels** · accuracy {metrics['accuracy']:.0%} · balanced accuracy (UAR) "
                   f"{metrics['uar']:.0%} · macro-F1 {metrics['macro_f1']:.2f}")

    if len(ok):
        st.write("")
        eyebrow("Emotions heard")
        counts = ok.predicted_emotion.value_counts().reindex(emotions, fill_value=0).sort_values(ascending=False)
        st.altair_chart(emotion_bars(counts, height=max(150, 32 * len(emotions))), use_container_width=True)

    if len(timeline) and (timeline.groupby("row").size() > 1).any():
        st.write("")
        eyebrow("How the emotion moves over time")
        label_col = next((c for c in ("patient_id", "file") if c in results), results.columns[0])
        rows = [r for r, n in timeline.groupby("row").size().items() if n > 1]
        pick = st.selectbox("Recording", rows, label_visibility="collapsed",
                            format_func=lambda r: f"{results.at[r, label_col]}  ·  {results.at[r, 'duration_s']:.0f} s")
        st.altair_chart(timeline_chart(timeline[timeline.row == pick], emotions), use_container_width=True)

    st.write("")
    h1, h2 = st.columns([3, 1])
    with h1:
        eyebrow("Every prediction")
    show_probs = h2.toggle("All probabilities", value=False)
    view = results.copy()
    view["predicted_emotion"] = [f"{EMO_ICON.get(e, '')} {e}" if isinstance(e, str) else "—"
                                 for e in view.predicted_emotion]
    hide = [] if show_probs else [c for c in view if c.startswith("prob_")]
    if not (view.get("error", pd.Series(dtype=str)).fillna("") != "").any():
        hide += ["error"]
    st.dataframe(
        view.drop(columns=[c for c in hide if c in view]), use_container_width=True, hide_index=True,
        column_config={
            "predicted_emotion": st.column_config.TextColumn("emotion"),
            "confidence": st.column_config.ProgressColumn("confidence", min_value=0, max_value=1, format="%.2f"),
            "negative_affect": st.column_config.ProgressColumn("negative affect", min_value=0, max_value=1,
                                                               format="%.2f"),
            "duration_s": st.column_config.NumberColumn("duration", format="%.1f s"),
            "n_segments": st.column_config.NumberColumn("windows"),
            **{f"prob_{e}": st.column_config.NumberColumn(e, format="%.2f") for e in emotions},
        })
    d1, d2, _ = st.columns([1, 1, 3])
    d1.download_button("⬇  CSV", results.to_csv(index=False), "predictions.csv", "text/csv",
                       use_container_width=True)
    buf = io.BytesIO(); results.to_excel(buf, index=False)
    d2.download_button("⬇  Excel", buf.getvalue(), "predictions.xlsx", use_container_width=True)
    st.caption(f"Computed with {info(used)[0]}. Downloads contain every column, including all probabilities.")


def run_and_store(key, **kwargs):
    """Run the batch app and keep the results in session_state, so later reruns
    (e.g. picking a recording in the timeline) do not wipe them."""
    bar = st.progress(0.0)
    res, tl, metrics = batch.run(output_path=None, predictor=predictor,
                                 progress=lambda i, n, p: bar.progress(i / n, text=f"Listening to {Path(p).name}"),
                                 **kwargs)
    bar.empty()
    st.session_state[key] = (res, tl, metrics, model_name, list(predictor.emotions))


def how_it_works():
    steps = [("01 · Drop", "Bring the voices", "Audio files, a folder, or the CSV/Excel table of a study."),
             ("02 · Listen", "The model listens", "Every 3-second window, even through background noise."),
             ("03 · Read", "See the emotion", "Emotion, confidence and a timeline per recording, ready to export.")]
    for col, (n, b, p) in zip(st.columns(3, gap="medium"), steps):
        html(f'<div class="step{" on" if n.startswith("01") else ""}"><span class="n">{n}</span><b>{b}</b><p>{p}</p></div>',
             col)
    st.write("")


# ----------------------------------------------------------------------------------------- sections
# A radio keeps its value across reruns (st.tabs resets to the first tab whenever an input changes);
# the CSS above draws it as a segmented control.
section = st.radio("Section", ["Live", "Upload", "Dataset", "Performance"], horizontal=True,
                   label_visibility="collapsed", key="section")
st.write("")

if section == "Live":
    title("Live", "The emotion of this very moment")
    html('<p class="muted">Speak into the microphone. The audio is streamed to the model continuously and every '
         'instant gets an emotion while you are still talking, together with the probability of every emotion '
         'and a scrolling timeline. Pauses are detected and left out.</p>')
    with st.expander("Live settings"):
        c1, c2, c3 = st.columns(3)
        ctx = c1.selectbox("What the model hears", ["sentence", 2.0, 3.0],
                           format_func=lambda v: "The current sentence ★" if v == "sentence" else f"Last {v:.0f} s",
                           help="The current sentence: from its first word up to now (at most 4 s), like the "
                                "whole sentences the model was trained on. The most accurate (0.64 vs 0.50 balanced "
                                "accuracy for a fixed 2 s window on unseen speakers). A fixed window mixes the "
                                "end of the previous sentence into the current one.")
        hop = c2.select_slider("Update every", [0.1, 0.25, 0.5, 1.0], value=0.25, format_func=lambda v: f"{v:g} s",
                               help="How often a new emotion is produced.")
        smooth = c3.select_slider("Smoothing", [0.0, 0.2, 0.4, 0.6, 0.8], value=0.0,
                                  format_func=lambda v: {0.0: "off"}.get(v, f"{v:.1f}"),
                                  help="Blends each instant with the previous ones to avoid flicker. 0 = the raw "
                                       "output of every window.")
    try:
        server = get_live_server()
    except Exception as e:
        st.error(f"The live server could not start: {e}"); st.stop()
    mode = "utterance" if ctx == "sentence" else "window"
    components.html(live_page("live_component.html",
                              live_config(server, model_name, predictor, mode=mode, hop_s=hop, smoothing=smooth,
                                          window_s=2.0 if mode == "utterance" else ctx)),
                    height=1010, scrolling=False)
    st.caption(f"Model: {info(model_name)[0]}. Changing a setting or the model restarts the live session. "
               "Recordings stay on this computer: the microphone audio goes only to the local model server. "
               "**Open widget** shows the same live recognition as a compact bar in a small window.")

elif section == "Upload":
    if "upload_results" not in st.session_state:
        how_it_works()
    files = st.file_uploader("Recordings", accept_multiple_files=True, label_visibility="collapsed",
                             type=["wav", "flac", "ogg", "mp3", "m4a"])
    if st.button("Analyse emotions", type="primary", disabled=not files):
        with tempfile.TemporaryDirectory() as tmp:
            for f in files:
                (Path(tmp) / f.name).write_bytes(f.getbuffer())
            run_and_store("upload_results", input_path=tmp)
    if "upload_results" in st.session_state:
        res, tl, metrics, used, emos = st.session_state["upload_results"]
        show_results(res, tl, metrics, emos, used)

elif section == "Dataset":
    title("Study dataset", "Analyse a whole folder or table")
    html('<p class="muted">A folder of recordings, or a CSV / Excel table with one row per recording. '
         'Extra columns (patient ID, visit, date …) are kept in the output.</p>')
    path = st.text_input("Path", placeholder="/path/to/recordings   or   /path/to/patients.csv",
                         label_visibility="collapsed")
    with st.expander("Options"):
        c1, c2 = st.columns(2)
        path_col = c1.text_input("Audio-path column", placeholder="auto-detected",
                                 help="Only for tables. Left empty, a column such as 'path' or 'audio_path' is used.")
        label_col = c2.text_input("True-emotion column", placeholder="none",
                                  help="If your table has true labels, the predictions are scored against them.")
    if st.button("Analyse dataset", type="primary", disabled=not path):
        try:
            run_and_store("disk_results", input_path=path.strip(), path_column=path_col or None,
                          label_column=label_col or None)
        except Exception as e:
            st.session_state.pop("disk_results", None)
            st.error(str(e))
    if "disk_results" in st.session_state:
        res, tl, metrics, used, emos = st.session_state["disk_results"]
        show_results(res, tl, metrics, emos, used)

else:
    figs = REPORTS_DIR / "figures"
    r, a = _load_json("multicorpus/wavlm_results.json"), _load_json("multicorpus/wavlm_noiseaug_results.json")
    head = a.get("noise_aug_head") if a.get("decision", {}).get("default_model") == "noise_aug_head" else None
    per = head["per_corpus_test"] if head else r.get("all_corpora", {}).get("per_corpus_test")
    loco = head.get("loco", {}) if head else r.get("loco", {})

    if per:
        title("01 · Corpus by corpus", "How well the recommended model hears")
        html('<p class="muted">Balanced accuracy (UAR) on speakers never seen in training. <b>New source</b>: '
             'the same corpus left out of training entirely, the realistic expectation for recordings from a '
             'new setting such as patients.</p>')
        df = pd.DataFrame([{"corpus": CORPUS_NAME.get(c, c), "test clips": v["n"], "seen in training": v["uar"],
                            "new source": loco.get(c, {}).get("uar")} for c, v in per.items()]
                          ).sort_values("seen in training", ascending=False)
        st.dataframe(df, hide_index=True, use_container_width=True, column_config={
            "seen in training": st.column_config.ProgressColumn(min_value=0, max_value=1, format="%.2f"),
            "new source": st.column_config.ProgressColumn(min_value=0, max_value=1, format="%.2f")})
        with st.expander("Figure"):
            if (figs / "fig13_multicorpus.png").exists():
                st.image(str(figs / "fig13_multicorpus.png"))

    if a:
        st.write(""); st.write("")
        title("02 · Background noise", "Steady when the room gets loud")
        html('<p class="muted">UAR as white noise gets louder (lower SNR = more noise). Training with noisy '
             'copies keeps the model stable.</p>')
        rows = []
        for label, key in (("trained on clean audio", "clean_head"), ("noise-augmented ★", "noise_aug_head")):
            for name, lv in a[key]["noise_uar"].items():
                rows.append({"test speakers": CORPUS_NAME.get(name.replace("_test", ""), name), "model": label,
                             **{k.replace(" dB", " dB SNR"): v for k, v in lv.items()}})
        st.dataframe(pd.DataFrame(rows).sort_values(["test speakers", "model"]), hide_index=True,
                     use_container_width=True,
                     column_config={c: st.column_config.NumberColumn(format="%.2f")
                                    for c in ("clean", "30 dB SNR", "20 dB SNR", "10 dB SNR")})
        with st.expander("Figure"):
            if (figs / "fig15_noise_combined.png").exists():
                st.image(str(figs / "fig15_noise_combined.png"))

    k = _load_json("kfold/results.json")
    if k:
        st.write(""); st.write("")
        title("03 · Pretrained vs from scratch", "Why a pretrained ear wins")
        html('<p class="muted">RAVDESS, 6-fold cross-validation over speakers (8 emotions).</p>')
        names = {"wavlm": "WavLM + head", "wav2vec2": "wav2vec 2.0 + head", "cnn": "CNN from scratch",
                 "svm": "SVM, handcrafted features"}
        df = pd.DataFrame([{"model": names.get(n, n), "UAR": np.mean([f["uar"] for f in v["folds"]]),
                            "± std": np.std([f["uar"] for f in v["folds"]], ddof=1)} for n, v in k.items()]
                          ).sort_values("UAR", ascending=False)
        st.dataframe(df, hide_index=True, use_container_width=True, column_config={
            "UAR": st.column_config.ProgressColumn(min_value=0, max_value=1, format="%.3f"),
            "± std": st.column_config.NumberColumn(format="%.3f")})
        with st.expander("Figure"):
            if (figs / "fig12_kfold.png").exists():
                st.image(str(figs / "fig12_kfold.png"))

    if not (per or k):
        st.info("No evaluation results yet - see README.")

st.write(""); st.write("")
st.caption("Speech Emotion Recognition. Research tool trained mostly on acted speech; "
           "not a medical device. Recordings are processed on this computer and never uploaded.")
