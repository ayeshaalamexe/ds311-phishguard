"""Small, safety-focused helpers for the PhishGuard Streamlit app."""
from __future__ import annotations

import base64
import html
import io
import json
import sys
from functools import lru_cache
from pathlib import Path

import pandas as pd
import streamlit as st
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

FIG = ROOT / "results" / "figures"
TABLES = ROOT / "results" / "tables"
METRICS = ROOT / "results" / "metrics"
RQ = ROOT / "results" / "research_questions"
REPORTS = ROOT / "results" / "reports"
MODELS = ROOT / "models"


def esc(value) -> str:
    """Escape any untrusted text before inserting it into HTML."""
    return html.escape(str(value), quote=True)


@st.cache_data(show_spinner=False)
def read_json(rel: str) -> dict:
    path = ROOT / rel
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


@st.cache_data(show_spinner=False)
def read_csv(rel: str) -> pd.DataFrame:
    path = ROOT / rel
    if not path.exists():
        return pd.DataFrame()
    for enc in ("utf-8", "latin-1"):
        try:
            return pd.read_csv(path, encoding=enc)
        except Exception:
            continue
    return pd.DataFrame()


def figure(rel: str) -> Path | None:
    path = FIG / rel
    return path if path.exists() else None


@lru_cache(maxsize=48)
def image_data_uri(rel: str, max_width: int = 1200) -> str | None:
    """Return a compressed inline image URI.

    Streamlit's media endpoint can fail behind its gzip middleware, so the app
    embeds figures directly instead of requesting ``/media/*.png``.
    """
    path = figure(rel)
    if path is None:
        return None
    try:
        with Image.open(path) as raw:
            image = raw.convert("RGBA")
            if image.width > max_width:
                height = max(1, round(image.height * max_width / image.width))
                image = image.resize((max_width, height), Image.Resampling.LANCZOS)
            buffer = io.BytesIO()
            image.save(buffer, format="WEBP", quality=88, method=6)
            payload = base64.b64encode(buffer.getvalue()).decode("ascii")
        return f"data:image/webp;base64,{payload}"
    except Exception:
        payload = base64.b64encode(path.read_bytes()).decode("ascii")
        return f"data:image/png;base64,{payload}"


def pct(value, digits: int = 1) -> str:
    try:
        return f"{100 * float(value):.{digits}f}%"
    except (TypeError, ValueError):
        return "—"


def num(value, digits: int = 0) -> str:
    try:
        return f"{float(value):,.{digits}f}"
    except (TypeError, ValueError):
        return "—"


def inject_css() -> None:
    st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Bebas+Neue&family=Inter:wght@300;400;500;600;700;800&family=JetBrains+Mono:wght@400;500&display=swap');

:root {
  --bg: #08080B;
  --panel: #141419;
  --panel-2: #1B1B22;
  --line: #2A2A33;
  --red: #E50914;
  --red-2: #FF2E3B;
  --teal: #2BD9A4;
  --blue: #5B8DEF;
  --amber: #FFB020;
  --muted: #9A9AA8;
  --text: #F5F5F7;
}

html, body, [data-testid="stAppViewContainer"] {
  background:
    radial-gradient(1100px 520px at 12% -10%, rgba(229,9,20,.22), transparent 60%),
    radial-gradient(900px 480px at 95% 0%, rgba(91,141,239,.10), transparent 55%),
    linear-gradient(180deg, #0B0B10 0%, #08080B 42%, #08080B 100%) !important;
  color: var(--text);
  font-family: 'Inter', sans-serif;
}

[data-testid="stHeader"] { background: transparent !important; }
[data-testid="stToolbar"] { right: 1rem; }
#MainMenu, footer { visibility: hidden; }
.block-container { padding-top: 1.1rem; padding-bottom: 4rem; max-width: 1280px; }

h1, h2, h3 { letter-spacing: .01em; }
h1 { font-family: 'Bebas Neue', sans-serif !important; font-size: clamp(2.6rem, 5vw, 4.7rem) !important; line-height: .95 !important; letter-spacing: .035em !important; }
h2 { font-weight: 750 !important; }
h3 { font-weight: 700 !important; }

/* Top navigation */
div[data-baseweb="tab-list"] {
  gap: .35rem;
  background: rgba(20,20,25,.72);
  border: 1px solid var(--line);
  border-radius: 999px;
  padding: .32rem;
  backdrop-filter: blur(12px);
  margin-bottom: 1.2rem;
}
button[data-baseweb="tab"] {
  border-radius: 999px !important;
  padding: .55rem 1.05rem !important;
  color: #C9C9D4 !important;
  font-weight: 600 !important;
  font-size: .88rem !important;
}
button[data-baseweb="tab"]:hover { color: white !important; background: rgba(255,255,255,.05) !important; }
button[data-baseweb="tab"][aria-selected="true"] {
  color: white !important;
  background: linear-gradient(135deg, var(--red), #9E0009) !important;
  box-shadow: 0 8px 28px rgba(229,9,20,.32);
}
div[data-baseweb="tab-highlight"], div[data-baseweb="tab-border"] { display: none; }

/* Hero */
.pg-hero {
  position: relative;
  overflow: hidden;
  border: 1px solid rgba(255,255,255,.08);
  border-radius: 26px;
  padding: 2.2rem 2.4rem 2rem;
  margin-bottom: 1.4rem;
  background:
    linear-gradient(115deg, rgba(229,9,20,.24), rgba(8,8,11,.35) 45%, rgba(8,8,11,.9)),
    radial-gradient(700px 300px at 82% 10%, rgba(229,9,20,.35), transparent 60%),
    #101015;
  box-shadow: 0 28px 80px rgba(0,0,0,.55), inset 0 1px 0 rgba(255,255,255,.06);
  animation: rise .55s ease both;
}
.pg-hero:before {
  content: ""; position: absolute; inset: 0;
  background-image: linear-gradient(rgba(255,255,255,.035) 1px, transparent 1px),
                    linear-gradient(90deg, rgba(255,255,255,.035) 1px, transparent 1px);
  background-size: 44px 44px; mask-image: linear-gradient(to bottom, black, transparent 80%);
  pointer-events: none;
}
.pg-hero:after {
  content: ""; position: absolute; width: 420px; height: 420px; right: -120px; top: -180px;
  background: radial-gradient(circle, rgba(229,9,20,.45), transparent 65%);
  filter: blur(8px); pointer-events: none;
}
.pg-kicker { color: #FF7A82; font-size: .76rem; font-weight: 800; letter-spacing: .24em; text-transform: uppercase; }
.pg-title { font-family: 'Bebas Neue', sans-serif; font-size: clamp(3rem, 7vw, 6.2rem); line-height: .9; letter-spacing: .04em; margin: .35rem 0 .4rem; }
.pg-title span { color: var(--red); text-shadow: 0 0 34px rgba(229,9,20,.55); }
.pg-sub { color: #D2D2DC; font-size: 1.02rem; max-width: 720px; line-height: 1.65; }
.pg-badges { display: flex; flex-wrap: wrap; gap: .5rem; margin-top: 1.15rem; }
.pg-badge { border: 1px solid rgba(255,255,255,.14); background: rgba(255,255,255,.055); border-radius: 999px; padding: .38rem .72rem; font-size: .74rem; color: #E8E8EF; font-weight: 600; }
.pg-badge.red { border-color: rgba(229,9,20,.45); background: rgba(229,9,20,.14); color: #FF9AA1; }
.pg-badge.green { border-color: rgba(43,217,164,.35); background: rgba(43,217,164,.10); color: #8DF0D2; }

/* Cards */
.pg-card {
  border: 1px solid var(--line);
  background: linear-gradient(180deg, rgba(27,27,34,.92), rgba(16,16,21,.94));
  border-radius: 20px; padding: 1.15rem 1.25rem;
  box-shadow: 0 18px 45px rgba(0,0,0,.35), inset 0 1px 0 rgba(255,255,255,.04);
}
[data-testid="stVerticalBlockBorderWrapper"] {
  background: linear-gradient(180deg, rgba(27,27,34,.92), rgba(16,16,21,.94));
  border: 1px solid var(--line) !important;
  border-radius: 20px !important;
  padding: .35rem .55rem;
  box-shadow: 0 18px 45px rgba(0,0,0,.30), inset 0 1px 0 rgba(255,255,255,.035);
}
[data-testid="stVerticalBlockBorderWrapper"] > div { border: none !important; }
.pg-card h3 { margin: .1rem 0 .4rem 0; }
.pg-muted { color: var(--muted); font-size: .86rem; line-height: 1.55; }
.pg-mono { font-family: 'JetBrains Mono', monospace; font-size: .82rem; }
.pg-figure { margin: 0 0 .9rem; }
.pg-figure img { display: block; width: 100%; height: auto; border: 1px solid var(--line); border-radius: 14px; background: #0C0C10; }
.pg-figure figcaption { margin-top: .45rem; text-align: center; }

/* Metrics */
[data-testid="stMetric"] {
  background: linear-gradient(180deg, #1A1A21, #121217);
  border: 1px solid var(--line); border-radius: 16px; padding: .8rem 1rem;
  box-shadow: inset 0 1px 0 rgba(255,255,255,.035);
}
[data-testid="stMetricLabel"] { color: #A7A7B5 !important; font-size: .78rem !important; font-weight: 600 !important; }
[data-testid="stMetricValue"] { color: white !important; font-weight: 800 !important; }
[data-testid="stMetricValue"] p {
  font-size: clamp(1.25rem, 1.55vw, 1.7rem) !important;
  line-height: 1.12 !important;
  font-variant-numeric: tabular-nums;
  overflow: visible !important;
  text-overflow: clip !important;
  white-space: normal !important;
}
[data-testid="stMetricDelta"] { font-weight: 700 !important; }
[data-testid="stMetricDelta"] p {
  font-size: .72rem !important;
  line-height: 1.25 !important;
  overflow: visible !important;
  text-overflow: clip !important;
  white-space: normal !important;
}

/* Inputs */
[data-testid="stTextInput"] input {
  background: #101016 !important; border: 1px solid #33333E !important;
  border-radius: 14px !important; color: white !important;
  padding: .95rem 1.05rem !important; font-size: 1rem !important;
  font-family: 'JetBrains Mono', monospace !important;
}
[data-testid="stTextInput"] input:focus { border-color: var(--red) !important; box-shadow: 0 0 0 3px rgba(229,9,20,.18) !important; }
[data-testid="stTextInput"] label { color: #C7C7D2 !important; font-weight: 600 !important; }

.stButton > button, .stFormSubmitButton > button {
  border: 1px solid rgba(255,255,255,.10) !important;
  background: linear-gradient(135deg, var(--red), #A80009) !important;
  color: white !important; font-weight: 800 !important; letter-spacing: .01em;
  border-radius: 12px !important; padding: .72rem 1.2rem !important;
  box-shadow: 0 10px 26px rgba(229,9,20,.28);
  transition: transform .18s ease, box-shadow .18s ease, filter .18s ease;
}
.stButton > button:hover, .stFormSubmitButton > button:hover {
  transform: translateY(-1px); filter: brightness(1.08);
  box-shadow: 0 14px 34px rgba(229,9,20,.38);
}
.stButton > button:active { transform: translateY(0); }

/* Secondary buttons (example chips) */
div[data-testid="stHorizontalBlock"] .stButton > button[kind="secondary"] {
  background: rgba(255,255,255,.045) !important;
  border: 1px solid rgba(255,255,255,.12) !important;
  color: #DADAE4 !important; box-shadow: none !important;
  font-weight: 600 !important; font-size: .78rem !important;
  padding: .42rem .65rem !important;
}
div[data-testid="stHorizontalBlock"] .stButton > button[kind="secondary"]:hover {
  border-color: rgba(229,9,20,.55) !important; color: #FF9AA1 !important;
}

/* Tabs inside cards */
.stTabs [data-baseweb="tab-list"] { background: transparent; border: none; padding: 0; }
.stTabs [data-baseweb="tab"] { border-radius: 10px !important; padding: .4rem .7rem !important; }

/* Dataframes */
[data-testid="stDataFrame"] { border: 1px solid var(--line); border-radius: 14px; overflow: hidden; }
[data-testid="stExpander"] { border: 1px solid var(--line); border-radius: 14px; background: rgba(20,20,25,.7); }
[data-testid="stExpander"] summary { font-weight: 600; }

/* Sidebar */
[data-testid="stSidebar"] { background: #0C0C10; border-right: 1px solid #1E1E26; }
[data-testid="stSidebar"] .block-container { padding-top: 1.4rem; }

/* Divider */
hr { border-color: #23232B !important; }

/* Alert boxes */
[data-testid="stAlert"] { border-radius: 14px; }

/* Result hero */
.result-wrap { animation: rise .45s ease both; }
.result-card {
  position: relative; overflow: hidden; border-radius: 24px; padding: 1.6rem 1.7rem;
  border: 1px solid rgba(255,255,255,.10);
  background: linear-gradient(120deg, rgba(229,9,20,.16), rgba(20,20,25,.96) 48%, rgba(12,12,16,.98));
  box-shadow: 0 26px 70px rgba(0,0,0,.55), inset 0 1px 0 rgba(255,255,255,.06);
}
.result-card.safe {
  background: linear-gradient(120deg, rgba(43,217,164,.12), rgba(20,20,25,.96) 48%, rgba(12,12,16,.98));
}
.result-card:before {
  content: ""; position: absolute; inset: 0;
  background: repeating-linear-gradient(0deg, rgba(255,255,255,.018) 0 1px, transparent 1px 4px);
  pointer-events: none;
}
.result-head { display: flex; gap: 1.2rem; align-items: center; flex-wrap: wrap; }
.risk-ring {
  --p: 0; --ring: #E50914;
  width: 118px; height: 118px; border-radius: 50%; flex: 0 0 auto;
  background: conic-gradient(var(--ring) calc(var(--p) * 1%), #24242D 0);
  display: grid; place-items: center; position: relative;
  box-shadow: 0 0 34px color-mix(in srgb, var(--ring) 38%, transparent);
}
.risk-ring:before { content: ""; position: absolute; inset: 9px; border-radius: 50%; background: #101015; }
.risk-ring .ring-inner { position: relative; z-index: 1; text-align: center; }
.risk-ring .ring-inner b { font-size: 1.9rem; line-height: 1; display: block; letter-spacing: -.03em; }
.risk-ring .ring-inner small { color: #A8A8B6; font-size: .6rem; letter-spacing: .18em; font-weight: 800; }
.verdict { font-family: 'Bebas Neue', sans-serif; font-size: clamp(2.1rem, 4vw, 3.4rem); line-height: .92; letter-spacing: .035em; margin: 0; }
.verdict.red { color: #FF4D57; text-shadow: 0 0 30px rgba(229,9,20,.45); }
.verdict.green { color: #5CF0C5; text-shadow: 0 0 30px rgba(43,217,164,.35); }
.result-url { font-family: 'JetBrains Mono', monospace; font-size: .8rem; color: #C9C9D4; word-break: break-all; margin-top: .5rem; }
.result-meta { display: flex; flex-wrap: wrap; gap: .45rem; margin-top: .8rem; }
.meta-pill { border: 1px solid rgba(255,255,255,.12); background: rgba(255,255,255,.055); border-radius: 999px; padding: .3rem .6rem; font-size: .72rem; color: #DDDDE5; font-weight: 600; }
.meta-pill.red { border-color: rgba(229,9,20,.4); color: #FF9AA1; background: rgba(229,9,20,.12); }
.meta-pill.green { border-color: rgba(43,217,164,.35); color: #8DF0D2; background: rgba(43,217,164,.10); }
.prob-row { margin-top: 1rem; }
.prob-label { display: flex; justify-content: space-between; font-size: .76rem; color: #B8B8C5; margin-bottom: .25rem; }
.prob-track { height: 8px; background: #24242D; border-radius: 999px; overflow: hidden; }
.prob-fill { height: 100%; border-radius: 999px; animation: grow .8s cubic-bezier(.2,.8,.2,1) both; }
.prob-fill.red { background: linear-gradient(90deg, #8E0007, #FF3A45); box-shadow: 0 0 14px rgba(229,9,20,.5); }
.prob-fill.green { background: linear-gradient(90deg, #0C8F6B, #43F0C1); box-shadow: 0 0 14px rgba(43,217,164,.35); }
.reason { display: flex; gap: .6rem; padding: .55rem 0; border-bottom: 1px solid rgba(255,255,255,.055); font-size: .88rem; color: #D6D6E0; line-height: 1.5; }
.reason:last-child { border-bottom: none; }
.reason .dot { color: #FF4D57; font-weight: 900; }
.reason.safe .dot { color: #5CF0C5; }
.advice { border-left: 3px solid var(--red); background: rgba(229,9,20,.075); padding: .8rem 1rem; border-radius: 0 12px 12px 0; color: #F1D7D9; font-size: .88rem; line-height: 1.55; }
.advice.safe { border-left-color: var(--teal); background: rgba(43,217,164,.07); color: #D5F5EC; }
.history-item { border: 1px solid var(--line); border-radius: 14px; padding: .65rem .8rem; margin-bottom: .5rem; background: rgba(255,255,255,.025); }
.history-item .u { font-family: 'JetBrains Mono', monospace; font-size: .72rem; color: #C6C6D2; word-break: break-all; }
.history-item .s { font-size: .74rem; font-weight: 700; }
.feature-bar { height: 6px; background: #26262F; border-radius: 999px; overflow: hidden; margin-top: .2rem; }
.feature-bar span { display: block; height: 100%; border-radius: 999px; }

@keyframes rise { from { opacity: 0; transform: translateY(10px); } to { opacity: 1; transform: translateY(0); } }
@keyframes grow { from { width: 0 !important; } }
@keyframes pulse { 0%,100% { opacity: .65; } 50% { opacity: 1; } }

.pg-footer { margin-top: 2.2rem; padding-top: 1rem; border-top: 1px solid #1E1E26; color: #777785; font-size: .76rem; display: flex; justify-content: space-between; flex-wrap: wrap; gap: .5rem; }
.pg-footer b { color: #C9C9D4; }
.section-kicker { color: #FF7A82; font-size: .7rem; letter-spacing: .22em; font-weight: 800; text-transform: uppercase; margin-bottom: .2rem; }
.section-title { font-family: 'Bebas Neue', sans-serif; font-size: 2.2rem; letter-spacing: .035em; margin: 0 0 .2rem; }
</style>
""", unsafe_allow_html=True)


def footer() -> None:
    st.markdown("""
<div class="pg-footer">
  <div><b>PHISHGUARD</b> · DS-311 Data Mining · Group 4 · NUST BS Artificial Intelligence</div>
  <div>URLs are analysed as text only. PhishGuard never opens, resolves or visits a submitted link.</div>
</div>
""", unsafe_allow_html=True)
