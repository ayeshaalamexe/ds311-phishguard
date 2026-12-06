# PhishGuard: Streamlit app, dark futuristic cybersecurity UI
# The app only reads the URL as TEXT. It never opens or visits a URL.
import html as _html
import json
import re
import sys
from datetime import datetime
from pathlib import Path
from urllib.parse import quote, urlparse

import altair as alt
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

BASE = Path(__file__).parent          # the product/ folder
ROOT = BASE if (BASE / "results").exists() else BASE.parent   # repo folder (has results/ from the Mining Lead)
sys.path.insert(0, str(BASE))

from url_features import (FEATURE_NAMES, FEATURE_TEXT, normalize_url, url_features,
                          predict_scores, explain_features, explain_text, template_notes,
                          verdict_from_score, url_parts, url_red_flags, overview_sentence,
                          build_reference_matrix, nearest_training_urls, exact_training_label)

st.set_page_config(page_title="PhishGuard", page_icon="🛡️", layout="wide",
                   initial_sidebar_state="expanded")

LOG_PATH = BASE / "data" / "check_log.csv"                  # saved history of checked URLs
LOG_COLUMNS = ["time", "url", "score", "verdict"]
REFERENCE_PATH = BASE / "data" / "reference_urls.csv"       # sample of training URLs (for similarity)
TRAINING_PATH = BASE / "data" / "training_urls.csv.gz"      # all training URLs (for exact match)

VERDICT_LABEL = {"Legitimate": "Safe", "Suspicious": "Suspicious", "Phishing": "Phishing"}


# ================================================================== data helpers (unchanged logic)
@st.cache_resource
def load_bundle():
    return joblib.load(BASE / "models" / "phishguard_bundle.joblib")


@st.cache_data
def load_csv(path):
    return pd.read_csv(path)


@st.cache_resource
def load_thresholds():
    """Alert thresholds saved by the notebook (config.json). Falls back to 0.7 / 0.3."""
    try:
        cfg = json.load(open(BASE / "models" / "config.json"))
        return float(cfg.get("threshold_high", 0.7)), float(cfg.get("threshold_medium", 0.3))
    except (OSError, ValueError):
        return 0.7, 0.3


@st.cache_resource
def load_reference(_bundle):
    """Reference training URLs + their TF-IDF vectors, and a lookup of ALL training URLs."""
    reference, ref_matrix, lookup = None, None, {}
    if REFERENCE_PATH.exists():
        reference = pd.read_csv(REFERENCE_PATH)
        ref_matrix = build_reference_matrix(_bundle, reference["URL"])
    if TRAINING_PATH.exists():
        full = pd.read_csv(TRAINING_PATH)
        lookup = dict(zip(full["URL"].astype(str), full["is_phish"].astype(int)))
    return reference, ref_matrix, lookup


def show_csv_if_exists(path, title):
    if Path(path).exists():
        st.subheader(title)
        st.dataframe(load_csv(path), hide_index=True)


def show_image_if_exists(path, caption):
    if Path(path).exists():
        st.image(str(path), caption=caption)


def read_saved_log():
    if LOG_PATH.exists():
        try:
            return pd.read_csv(LOG_PATH)
        except Exception:
            return pd.DataFrame(columns=LOG_COLUMNS)
    return pd.DataFrame(columns=LOG_COLUMNS)


def save_to_log(record):
    try:
        new_file = not LOG_PATH.exists()
        pd.DataFrame([record], columns=LOG_COLUMNS).to_csv(
            LOG_PATH, mode="a", header=new_file, index=False)
    except OSError:
        st.sidebar.warning("Could not write the history file. Only this session is remembered.")


def clear_history():
    st.session_state["history"] = []
    if LOG_PATH.exists():
        try:
            LOG_PATH.unlink()
        except OSError:
            pass


# "save to history file" preference. Kept in its own key so it survives page changes
# (Streamlit forgets widget keys on pages where the widget is not drawn).
def saving():
    return st.session_state.get("save_pref", True)


def _set_saving():
    st.session_state["save_pref"] = st.session_state["save_pref_widget"]


def _clear_result():
    st.session_state["last_result"] = None


bundle = load_bundle()
THR_HIGH, THR_MED = load_thresholds()
reference, ref_matrix, training_lookup = load_reference(bundle)
st.session_state.setdefault("history", [])
st.session_state.setdefault("last_result", None)

# ================================================================== research questions (unchanged)
RESEARCH_QUESTIONS = [
    {
        "question": "RQ1: How many URL features are really needed to detect phishing?",
        "how": "Features were ranked with three methods (mutual information, chi-square and random "
               "forest importance). Then a random forest was trained on the top k features for "
               "different k, for all features and for URL-only features, and scored with 5-fold cross-validation.",
        "answer": "Look at the curve: the score stops improving after a small number of features, "
                  "so a short list of URL traits is enough. The exact numbers are in the table.",
        "tables": [(ROOT / "results" / "topk_curve.csv", "Score by number of features (Mining Lead)"),
                   (ROOT / "results" / "feature_ranking.csv", "Feature ranking (Mining Lead)")],
        "images": [(ROOT / "results" / "topk_curve.png", "How many features are needed")],
    },
    {
        "question": "RQ2: Which model detects phishing best, and what mistakes does it make?",
        "how": "Decision tree, naive Bayes, random forest and gradient boosting were compared on several "
               "feature sets, and two URL-text models (hand-made features, and TF-IDF on characters) "
               "were added. Metrics: ROC-AUC, phishing recall, missed phishing and false alarms per 1000 URLs.",
        "answer": "Tree-based models (random forest, gradient boosting) are compared with the simple baselines "
                  "in the tables. Read 'missed phishing per 1000' and 'false alarms per 1000' to see the cost of each model.",
        "tables": [(ROOT / "results" / "model_comparison.csv", "Model comparison (Mining Lead)"),
                   (BASE / "results" / "url_model_comparison.csv", "URL-text models (Product Lead)")],
        "images": [(BASE / "results" / "confusion_roc_final.png", "Final model, out-of-fold predictions")],
    },
    {
        "question": "RQ3: Is the very high score real, or caused by data leakage and shortcuts?",
        "how": "Features that alone predict the label too well were removed. Cross-validation was repeated so that "
               "the same domain never appears in both train and test, and the URL shape (https, www, nothing after "
               "the name) was tested as a shortcut.",
        "answer": "Much of the very high score comes from the URL shape: in this dataset every legitimate URL has the form "
                  "https://www.name.tld. Other shapes are scored as risky even when harmless. See the tables.",
        "tables": [(ROOT / "results" / "leakage_check.csv", "Leakage check (Mining Lead)"),
                   (BASE / "results" / "shortcut_check.csv", "Shortcut check (Product Lead)"),
                   (BASE / "results" / "template_share.csv", "What a legitimate URL looks like in the data")],
        "images": [],
    },
    {
        "question": "RQ4: Do phishing URLs fall into different types?",
        "how": "K-means clustering on the URL-only features of phishing URLs. The number of groups was chosen with "
               "the silhouette score, and each group was described by its average values.",
        "answer": "Three loose groups were found (see the Cluster explorer tab). The groups overlap, so they are "
                  "tendencies and not sharp types.",
        "tables": [(ROOT / "results" / "cluster_profiles.csv", "Cluster profiles (Mining Lead)")],
        "images": [(ROOT / "results" / "clusters_pca.png", "Clusters in a 2D PCA view")],
    },
    {
        "question": "RQ5: Can phishers change their URLs to avoid detection, and where should the alert threshold be?",
        "how": "Phishing URLs were changed in simple ways (for example forcing https or keeping only the home page) "
               "and re-scored. The alert threshold was varied to see how missed phishing and false alarms trade off.",
        "answer": "See how much the detection rate drops after each change, and how the threshold moves "
                  "missed phishing against false alarms. The app uses a high and a medium threshold.",
        "tables": [(BASE / "results" / "robustness_table.csv", "Robustness: URLs changed to evade the model"),
                   (BASE / "results" / "threshold_table.csv", "Choosing the alert threshold")],
        "images": [],
    },
]

# ================================================================== design system
THEMES = {
    "dark": dict(bg="#05061a", bg2="#0a0c2b", card="rgba(24,26,60,0.55)", border="rgba(139,92,246,0.30)",
                 text="#ecebff", muted="#9ea3c8", accent="#8b5cf6", accent2="#6d28d9", cyan="#22d3ee",
                 green="#2dd4bf", red="#fb4b6b", amber="#fbbf24", input="rgba(10,12,36,0.85)",
                 grid="rgba(158,163,200,0.18)", glow="rgba(139,92,246,0.50)", orb1="rgba(124,58,237,0.38)",
                 orb2="rgba(34,211,238,0.20)", side="rgba(7,8,26,0.94)", shadow="0 12px 40px rgba(0,0,0,0.45)"),
    "light": dict(bg="#f3f2ff", bg2="#e9e7ff", card="rgba(255,255,255,0.72)", border="rgba(109,40,217,0.22)",
                  text="#1a1840", muted="#5d5f88", accent="#7c3aed", accent2="#5b21b6", cyan="#0891b2",
                  green="#0d9488", red="#e11d48", amber="#d97706", input="rgba(255,255,255,0.9)",
                  grid="rgba(26,24,64,0.14)", glow="rgba(124,58,237,0.30)", orb1="rgba(167,139,250,0.45)",
                  orb2="rgba(34,211,238,0.25)", side="rgba(255,255,255,0.92)", shadow="0 12px 34px rgba(76,29,149,0.14)"),
}


def theme():
    return THEMES["dark" if st.session_state.get("dark_mode", True) else "light"]


def html(block):
    """Render raw HTML. Leading spaces and blank lines are removed so markdown never treats it as code."""
    st.markdown("\n".join(l.strip() for l in block.splitlines() if l.strip()), unsafe_allow_html=True)


def esc(text):
    return _html.escape(str(text)).replace("$", "&#36;")


# ---- Lucide icons (inline SVG paths)
ICONS = {
    "layout": '<rect width="7" height="9" x="3" y="3" rx="1"/><rect width="7" height="5" x="14" y="3" rx="1"/>'
              '<rect width="7" height="9" x="14" y="12" rx="1"/><rect width="7" height="5" x="3" y="16" rx="1"/>',
    "history": '<path d="M3 12a9 9 0 1 0 9-9 9.75 9.75 0 0 0-6.74 2.74L3 8"/><path d="M3 3v5h5"/><path d="M12 7v5l4 2"/>',
    "chart": '<path d="M3 3v16a2 2 0 0 0 2 2h16"/><path d="M18 17V9"/><path d="M13 17V5"/><path d="M8 17v-3"/>',
    "settings": '<path d="M12.22 2h-.44a2 2 0 0 0-2 2v.18a2 2 0 0 1-1 1.73l-.43.25a2 2 0 0 1-2 0l-.15-.08a2 2 0 0 0-2.73.73l-.22.38a2 2 0 0 0 .73 2.73l.15.1a2 2 0 0 1 1 1.72v.51a2 2 0 0 1-1 1.74l-.15.09a2 2 0 0 0-.73 2.73l.22.38a2 2 0 0 0 2.73.73l.15-.08a2 2 0 0 1 2 0l.43.25a2 2 0 0 1 1 1.73V20a2 2 0 0 0 2 2h.44a2 2 0 0 0 2-2v-.18a2 2 0 0 1 1-1.73l.43-.25a2 2 0 0 1 2 0l.15.08a2 2 0 0 0 2.73-.73l.22-.39a2 2 0 0 0-.73-2.73l-.15-.08a2 2 0 0 1-1-1.74v-.5a2 2 0 0 1 1-1.74l.15-.09a2 2 0 0 0 .73-2.73l-.22-.38a2 2 0 0 0-2.73-.73l-.15.08a2 2 0 0 1-2 0l-.43-.25a2 2 0 0 1-1-1.73V4a2 2 0 0 0-2-2z"/><circle cx="12" cy="12" r="3"/>',
    "help": '<circle cx="12" cy="12" r="10"/><path d="m4.93 4.93 4.24 4.24"/><path d="m14.83 9.17 4.24-4.24"/>'
            '<path d="m14.83 14.83 4.24 4.24"/><path d="m9.17 14.83-4.24 4.24"/><circle cx="12" cy="12" r="4"/>',
    "link": '<path d="M10 13a5 5 0 0 0 7.54.54l3-3a5 5 0 0 0-7.07-7.07l-1.72 1.71"/>'
            '<path d="M14 11a5 5 0 0 0-7.54-.54l-3 3a5 5 0 0 0 7.07 7.07l1.71-1.71"/>',
    "zap": '<path d="M4 14a1 1 0 0 1-.78-1.63l9.9-10.2a.5.5 0 0 1 .86.46l-1.92 6.02A1 1 0 0 0 13 10h7a1 1 0 0 1 .78 1.63l-9.9 10.2a.5.5 0 0 1-.86-.46l1.92-6.02A1 1 0 0 0 11 14z"/>',
    "cpu": '<rect width="16" height="16" x="4" y="4" rx="2"/><rect width="6" height="6" x="9" y="9" rx="1"/>'
           '<path d="M15 2v2"/><path d="M15 20v2"/><path d="M2 15h2"/><path d="M2 9h2"/><path d="M20 15h2"/>'
           '<path d="M20 9h2"/><path d="M9 2v2"/><path d="M9 20v2"/>',
    "shieldcheck": '<path d="M20 13c0 5-3.5 7.5-7.66 8.95a1 1 0 0 1-.67-.01C7.5 20.5 4 18 4 13V6a1 1 0 0 1 1-1c2 0 4.5-1.2 6.24-2.72a1.17 1.17 0 0 1 1.52 0C14.51 3.81 17 5 19 5a1 1 0 0 1 1 1z"/><path d="m9 12 2 2 4-4"/>',
}


def lucide(name, size=22, color="currentColor", sw=2):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" viewBox="0 0 24 24" '
            f'fill="none" stroke="{color}" stroke-width="{sw}" stroke-linecap="round" '
            f'stroke-linejoin="round">{ICONS[name]}</svg>')


def icon_uri(name, color="black"):
    return 'url("data:image/svg+xml;utf8,' + quote(lucide(name, 24, color), safe="") + '")'


def shield_svg(kind="hero", size=120):
    pal = {"hero": ("#c4b5fd", "#6d28d9", "#22d3ee", "139,92,246"),
           "safe": ("#5eead4", "#0f766e", "#ffffff", "45,212,191"),
           "phish": ("#fda4af", "#be123c", "#ffffff", "251,75,107"),
           "warn": ("#fde68a", "#b45309", "#ffffff", "251,191,36")}[kind]
    top, bottom, mark_color, rgb = pal
    gid = f"sg_{kind}"
    if kind in ("hero", "safe"):
        mark = (f'<path d="M21 33l8 8 15-17" fill="none" stroke="{mark_color}" stroke-width="5" '
                f'stroke-linecap="round" stroke-linejoin="round"/>')
    else:
        mark = (f'<path d="M32 19v16" stroke="{mark_color}" stroke-width="5" stroke-linecap="round"/>'
                f'<circle cx="32" cy="44" r="3" fill="{mark_color}"/>')
    return (f'<svg width="{size}" height="{size}" viewBox="0 0 64 64" xmlns="http://www.w3.org/2000/svg" '
            f'style="filter:drop-shadow(0 0 16px rgba({rgb},0.75))">'
            f'<defs><linearGradient id="{gid}" x1="0" y1="0" x2="0" y2="1">'
            f'<stop offset="0" stop-color="{top}"/><stop offset="1" stop-color="{bottom}"/></linearGradient></defs>'
            f'<path d="M32 4 L54 12 V30 C54 44 45 54 32 60 C19 54 10 44 10 30 V12 Z" fill="url(#{gid})"/>'
            f'<path d="M32 9 L49 15 V30 C49 41 42 49 32 54 C22 49 15 41 15 30 V15 Z" fill="rgba(5,6,26,0.42)"/>'
            f'{mark}</svg>')


BASE_CSS = """
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

.stApp, .stApp p, .stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp label, .stApp input,
.stApp textarea, .stApp button, .pg-font { font-family: 'Inter', 'Poppins', system-ui, sans-serif; }
.stApp { background:
    radial-gradient(1100px 600px at 80% -10%, var(--orb1), transparent 60%),
    radial-gradient(900px 500px at -10% 30%, var(--orb2), transparent 60%),
    linear-gradient(160deg, var(--bg) 0%, var(--bg2) 100%) !important;
  background-attachment: fixed !important; color: var(--text); }
#MainMenu, footer, .stDeployButton { display: none !important; }
header[data-testid="stHeader"] { background: transparent !important; }
.block-container { max-width: 1120px; padding-top: 2.2rem; padding-bottom: 4rem; }

/* ---------- typography ---------- */
.stApp h1, .stApp h2, .stApp h3, .stApp h4 { color: var(--text) !important; letter-spacing: -0.02em; }
.stApp p, .stApp li, .stApp label, [data-testid="stMarkdownContainer"] { color: var(--text); }
[data-testid="stCaptionContainer"], .stApp small { color: var(--muted) !important; }
.stApp a { color: var(--cyan); }

/* ---------- sidebar ---------- */
[data-testid="stSidebar"] { background: var(--side) !important; backdrop-filter: blur(18px);
  border-right: 1px solid var(--border); }
[data-testid="stSidebar"][aria-expanded="true"] { min-width: 272px; max-width: 272px; }
.pg-logo { display:flex; align-items:center; gap:12px; padding: 6px 4px 22px 4px; }
.pg-logo b { font-size: 1.35rem; font-weight: 800; letter-spacing: -0.03em;
  background: linear-gradient(90deg, #c4b5fd, #8b5cf6 55%, #22d3ee); -webkit-background-clip: text;
  background-clip: text; color: transparent; display:block; line-height:1.1; }
.pg-logo span { font-size: .72rem; color: var(--muted); display:block; margin-top:3px; }
.pg-spacer { min-height: 24vh; }
[data-testid="stSidebar"] [role="radiogroup"] { gap: 6px; }
[data-testid="stSidebar"] [role="radiogroup"] > label { padding: 12px 14px; border-radius: 12px; width: 100%;
  border: 1px solid transparent; transition: all .22s ease; cursor: pointer; color: var(--muted); align-items:center; }
[data-testid="stSidebar"] [role="radiogroup"] > label > div:first-of-type { display: none; }
[data-testid="stSidebar"] [role="radiogroup"] > label p { margin: 0; font-weight: 600; font-size: .95rem; color: inherit !important; }
[data-testid="stSidebar"] [role="radiogroup"] > label::before { content: ""; width: 19px; height: 19px; margin-right: 13px;
  flex: none; background-color: currentColor;
  -webkit-mask: var(--ico) center / contain no-repeat; mask: var(--ico) center / contain no-repeat; }
[data-testid="stSidebar"] [role="radiogroup"] > label:hover { background: var(--card); color: var(--text);
  transform: translateX(4px); border-color: var(--border); }
[data-testid="stSidebar"] [role="radiogroup"] > label:has(input:checked) {
  background: linear-gradient(135deg, var(--accent), var(--accent2)); color: #fff;
  box-shadow: 0 6px 22px var(--glow); border-color: transparent; }

/* ---------- hero ---------- */
.pg-hero { position: relative; text-align: center; padding: 18px 0 8px 0; overflow: visible; }
.pg-orb { position: absolute; border-radius: 50%; filter: blur(70px); z-index: 0; pointer-events: none; }
.pg-orb.o1 { width: 360px; height: 360px; background: var(--orb1); left: 8%; top: -40px; animation: drift 14s ease-in-out infinite; }
.pg-orb.o2 { width: 300px; height: 300px; background: var(--orb2); right: 8%; top: 20px; animation: drift 17s ease-in-out infinite reverse; }
.pg-shield-wrap { position: relative; z-index: 1; display: inline-block; margin-bottom: 10px; animation: float 5s ease-in-out infinite; }
.pg-shield-wrap::before, .pg-shield-wrap::after { content: ""; position: absolute; inset: -26px; border-radius: 50%;
  border: 1px solid var(--border); animation: ring 3.6s ease-out infinite; z-index: -1; }
.pg-shield-wrap::after { animation-delay: 1.8s; }
.pg-title { position: relative; z-index: 1; font-size: clamp(2rem, 5vw, 3.4rem); font-weight: 800; letter-spacing: -0.035em;
  margin: 4px 0 6px 0; background: linear-gradient(90deg, var(--text) 10%, #a78bfa 55%, #22d3ee 100%);
  -webkit-background-clip: text; background-clip: text; color: transparent; }
.pg-tag { position: relative; z-index: 1; color: var(--muted) !important; font-size: 1.15rem; margin: 0 0 6px 0; }
.pg-safe-note { position: relative; z-index: 1; color: var(--muted) !important; font-size: .82rem; margin-bottom: 22px; }

/* ---------- scanner (the only URL input) ---------- */
[data-testid="stForm"] { border: 1px solid var(--border) !important; border-radius: 20px; background: var(--card);
  backdrop-filter: blur(16px); padding: 12px 14px; box-shadow: var(--shadow); transition: all .25s ease; }
[data-testid="stForm"]:hover { border-color: var(--accent) !important; }
[data-testid="stForm"]:focus-within { border-color: var(--accent) !important;
  box-shadow: 0 0 0 1px var(--accent), 0 0 38px var(--glow), var(--shadow); }
[data-testid="stForm"] [data-testid="stHorizontalBlock"] { align-items: center; gap: .8rem; }
[data-testid="stForm"] [data-baseweb="input"], [data-testid="stForm"] [data-baseweb="base-input"] {
  background-color: transparent !important; border: none !important; }
[data-testid="stForm"] [data-baseweb="input"] { background-image: var(--link-ico); background-repeat: no-repeat;
  background-position: 12px center; }
[data-testid="stForm"] input { height: 54px; padding-left: 46px !important; font-size: 1.05rem; color: var(--text) !important;
  background: transparent !important; }
[data-testid="stForm"] input::placeholder { color: var(--muted); opacity: .8; }
[data-testid="InputInstructions"] { display: none !important; }
[data-testid="stFormSubmitButton"] button { width: 100%; height: 54px; border: none; border-radius: 14px; font-weight: 700;
  font-size: 1.02rem; letter-spacing: .02em; color: #fff !important;
  background: linear-gradient(135deg, #a78bfa 0%, #7c3aed 50%, #5b21b6 100%);
  box-shadow: 0 8px 26px var(--glow); transition: all .22s ease; }
[data-testid="stFormSubmitButton"] button p { color: #fff !important; }
[data-testid="stFormSubmitButton"] button:hover { transform: translateY(-2px); box-shadow: 0 12px 34px var(--glow); filter: brightness(1.1); }
[data-testid="stFormSubmitButton"] button:active { transform: translateY(0) scale(.98); }

/* ---------- loader ---------- */
.pg-loader { text-align: center; padding: 34px 10px; }
.pg-spin { width: 64px; height: 64px; margin: 0 auto 16px auto; border-radius: 50%;
  border: 3px solid var(--border); border-top-color: var(--accent); border-right-color: var(--cyan);
  animation: spin 0.9s linear infinite; box-shadow: 0 0 24px var(--glow); }
.pg-loader b { display:block; font-size: 1.05rem; }
.pg-loader span { color: var(--muted); font-size: .85rem; }
.pg-scanbar { height: 4px; width: min(360px, 70%); margin: 16px auto 0 auto; border-radius: 4px; overflow: hidden; background: var(--border); }
.pg-scanbar i { display:block; height:100%; width: 40%; border-radius: 4px;
  background: linear-gradient(90deg, transparent, var(--cyan), var(--accent), transparent); animation: sweep 1.2s ease-in-out infinite; }

/* ---------- result ---------- */
.pg-result { margin-top: 26px; padding: 34px 26px 26px 26px; border-radius: 24px; text-align: center; position: relative;
  background: var(--card); backdrop-filter: blur(16px); border: 1px solid var(--rc); box-shadow: 0 0 46px var(--rg), var(--shadow);
  animation: fadeUp .55s ease both; }
.pg-result.pg-safe  { --rc: rgba(45,212,191,.55);  --rg: rgba(45,212,191,.20);  --ac: var(--green); }
.pg-result.pg-phish { --rc: rgba(251,75,107,.60);  --rg: rgba(251,75,107,.24);  --ac: var(--red); }
.pg-result.pg-warn  { --rc: rgba(251,191,36,.55);  --rg: rgba(251,191,36,.20);  --ac: var(--amber); }
.pg-result h2 { font-size: clamp(1.6rem, 4vw, 2.3rem); font-weight: 800; margin: 12px 0 4px 0; color: var(--ac) !important; }
.pg-sub { color: var(--muted) !important; margin: 0 0 18px 0; font-size: 1.02rem; }
.pg-urlbox { display: inline-flex; align-items: center; gap: 10px; max-width: 100%; padding: 11px 16px; border-radius: 12px;
  background: var(--input); border: 1px solid var(--border); color: var(--text); margin-bottom: 20px; }
.pg-urlbox span { font-family: 'JetBrains Mono', ui-monospace, Consolas, monospace; font-size: .9rem; word-break: break-all; text-align: left; }
.pg-chips { display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 12px; margin-bottom: 18px; }
.pg-chip { padding: 14px; border-radius: 14px; background: var(--input); border: 1px solid var(--border); }
.pg-chip small { display:block; color: var(--muted); font-size: .72rem; text-transform: uppercase; letter-spacing: .08em; }
.pg-chip b { font-size: 1.45rem; font-weight: 800; color: var(--text); }
.pg-chip b.ac { color: var(--ac); }
.pg-meter { position: relative; height: 10px; border-radius: 10px; margin: 8px auto 6px auto; max-width: 620px;
  background: linear-gradient(90deg, var(--green), var(--amber) 55%, var(--red)); opacity: .9; }
.pg-meter .dot { position: absolute; top: 50%; width: 20px; height: 20px; border-radius: 50%; background: #fff;
  transform: translate(-50%,-50%); border: 3px solid var(--ac); box-shadow: 0 0 14px var(--ac); }
.pg-meter .tick { position: absolute; top: -3px; width: 2px; height: 16px; background: var(--text); opacity: .45; }
.pg-meter-lbl { display:flex; justify-content: space-between; max-width: 620px; margin: 0 auto; color: var(--muted); font-size: .72rem; }

/* ---------- cards / panels ---------- */
.pg-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(250px, 1fr)); gap: 18px; margin-top: 34px; }
.pg-card { padding: 26px 22px; border-radius: 20px; background: var(--card); backdrop-filter: blur(14px);
  border: 1px solid var(--border); box-shadow: var(--shadow); transition: all .28s ease; position: relative; overflow: hidden; }
.pg-card:hover { transform: translateY(-6px); border-color: var(--accent); box-shadow: 0 16px 44px var(--glow); }
.pg-card h3 { margin: 14px 0 6px 0; font-size: 1.12rem; font-weight: 700; }
.pg-card p { color: var(--muted) !important; margin: 0; font-size: .92rem; line-height: 1.5; }
.pg-ico { width: 52px; height: 52px; border-radius: 14px; display: grid; place-items: center; color: var(--cyan);
  background: linear-gradient(135deg, rgba(139,92,246,.28), rgba(34,211,238,.16)); border: 1px solid var(--border);
  box-shadow: 0 0 22px var(--glow); }
.pg-stat { padding: 18px 20px; border-radius: 18px; background: var(--card); border: 1px solid var(--border);
  backdrop-filter: blur(14px); box-shadow: var(--shadow); height: 100%; transition: all .25s ease; }
.pg-stat:hover { transform: translateY(-3px); border-color: var(--accent); }
.pg-stat small { color: var(--muted); font-size: .75rem; text-transform: uppercase; letter-spacing: .08em; }
.pg-stat b { display:block; font-size: 2rem; font-weight: 800; margin-top: 4px; color: var(--sc, var(--text)); }
.pg-tags { display: flex; flex-wrap: wrap; gap: 8px; margin: 6px 0 10px 0; }
.pg-tag-red, .pg-tag-green { padding: 7px 12px; border-radius: 999px; font-size: .84rem; font-weight: 500; text-align: left; }
.pg-tag-red { background: rgba(251,75,107,.14); border: 1px solid rgba(251,75,107,.45); color: var(--red); }
.pg-tag-green { background: rgba(45,212,191,.13); border: 1px solid rgba(45,212,191,.42); color: var(--green); }
.pg-panel { padding: 20px 22px; border-radius: 18px; background: var(--card); border: 1px solid var(--border);
  backdrop-filter: blur(14px); margin: 14px 0; }
.pg-panel h4 { margin: 0 0 8px 0; font-size: 1rem; }
.pg-panel p { margin: 0; color: var(--muted) !important; line-height: 1.55; }
.pg-pagehead { animation: fadeUp .5s ease both; margin-bottom: 14px; }
.pg-pagehead h1 { font-size: clamp(1.6rem, 3.4vw, 2.2rem); font-weight: 800; margin: 0 0 4px 0; }
.pg-pagehead p { color: var(--muted) !important; margin: 0; }
.pg-footer { text-align: center; color: var(--muted); font-size: .78rem; margin-top: 40px; }

/* ---------- streamlit widgets ---------- */
.stButton > button { border-radius: 12px; border: 1px solid var(--border); background: var(--card); color: var(--text);
  transition: all .22s ease; font-weight: 600; backdrop-filter: blur(10px); }
.stButton > button:hover { border-color: var(--accent); color: var(--text); transform: translateY(-2px); box-shadow: 0 8px 24px var(--glow); }
.stButton > button:active { transform: scale(.97); }
.st-key-goback button, .st-key-again button { background: linear-gradient(135deg, #a78bfa, #7c3aed 55%, #5b21b6); color: #fff !important;
  border: none; padding: .75rem 1.6rem; font-size: 1rem; box-shadow: 0 8px 26px var(--glow); }
.st-key-goback button p, .st-key-again button p { color: #fff !important; }
.st-key-goback button { background: linear-gradient(135deg, #fb7185, #e11d48 55%, #9f1239); box-shadow: 0 8px 26px rgba(251,75,107,.45); }
.stDownloadButton > button { border-radius: 12px; border: 1px solid var(--border); background: var(--card); color: var(--text); }
[data-testid="stMetric"] { background: var(--card); border: 1px solid var(--border); border-radius: 16px; padding: 14px 16px;
  backdrop-filter: blur(12px); }
[data-testid="stMetricLabel"] p { color: var(--muted) !important; }
[data-testid="stExpander"] { border: 1px solid var(--border) !important; border-radius: 16px; background: var(--card);
  backdrop-filter: blur(12px); overflow: hidden; }
[data-testid="stExpander"] summary:hover { color: var(--accent); }
[data-testid="stAlert"] { border-radius: 14px; backdrop-filter: blur(10px); }
[data-baseweb="tab-list"] { gap: 6px; border-bottom: 1px solid var(--border); }
[data-baseweb="tab"] { border-radius: 10px 10px 0 0; color: var(--muted); }
[data-baseweb="tab"][aria-selected="true"] { color: var(--text); }
[data-baseweb="tab-highlight"] { background: linear-gradient(90deg, var(--accent), var(--cyan)) !important; height: 3px !important; }
[data-baseweb="select"] > div, [data-baseweb="input"], [data-baseweb="base-input"] { background-color: var(--input) !important;
  border-color: var(--border) !important; color: var(--text) !important; border-radius: 12px; }
.stTextInput input, .stSelectbox div, .stMultiSelect div { color: var(--text); }
[data-testid="stCode"], .stCodeBlock, pre { border-radius: 12px !important; border: 1px solid var(--border); }
[data-testid="stDataFrame"] { border: 1px solid var(--border); border-radius: 14px; overflow: hidden; }
[data-testid="stProgress"] > div > div > div > div { background: linear-gradient(90deg, var(--accent), var(--cyan)); }
hr { border-color: var(--border); }

/* ---------- animations ---------- */
@keyframes float { 0%,100% { transform: translateY(0); } 50% { transform: translateY(-10px); } }
@keyframes ring { 0% { transform: scale(.75); opacity: .9; } 100% { transform: scale(1.6); opacity: 0; } }
@keyframes drift { 0%,100% { transform: translate(0,0); } 50% { transform: translate(30px,-20px); } }
@keyframes spin { to { transform: rotate(360deg); } }
@keyframes sweep { 0% { transform: translateX(-120%); } 100% { transform: translateX(300%); } }
@keyframes fadeUp { from { opacity: 0; transform: translateY(14px); } to { opacity: 1; transform: none; } }
@media (prefers-reduced-motion: reduce) { * { animation: none !important; transition: none !important; } }

/* ---------- responsive ---------- */
@media (max-width: 768px) {
  .block-container { padding: 1.2rem 1rem 3rem 1rem; }
  .pg-orb { display: none; }
  .pg-result { padding: 24px 14px 18px 14px; }
  [data-testid="stForm"] [data-testid="stHorizontalBlock"] { flex-direction: column; }
  [data-testid="stForm"] [data-testid="stColumn"] { width: 100% !important; flex: 1 1 100% !important; }
}
"""


def inject_css():
    t = theme()
    root = ":root{" + "".join(f"--{k}:{v};" for k, v in t.items()) + f"--link-ico:{icon_uri('link', t['accent'])};" + "}"
    nav = ""
    for i, name in enumerate(["layout", "history", "chart", "settings", "help"], start=1):
        nav += (f'[data-testid="stSidebar"] [role="radiogroup"] > label:nth-of-type({i})'
                f'{{--ico:{icon_uri(name)};}}')
    st.markdown(f"<style>{root}{BASE_CSS}{nav}</style>", unsafe_allow_html=True)


def page_head(title, sub):
    html(f'<div class="pg-pagehead"><h1>{title}</h1><p>{sub}</p></div>')


def stat_card(label, value, color="var(--text)"):
    return f'<div class="pg-stat" style="--sc:{color}"><small>{label}</small><b>{value}</b></div>'


# ================================================================== scanning
def validate_url(raw):
    """Return ((url, assumed), None) if the text looks like a URL, else (None, error message)."""
    raw = (raw or "").strip()
    if raw == "":
        return None, "Please enter a URL to scan."
    if len(raw) > 2000:
        return None, "That URL is too long (more than 2000 characters)."
    if re.search(r"\s", raw):
        return None, "A URL cannot contain spaces. Please check it and try again."
    try:
        url, assumed = normalize_url(raw)
        p = urlparse(url)
        host = p.hostname
    except ValueError:
        return None, "That does not look like a valid URL."
    if p.scheme not in ("http", "https"):
        return None, "Only http:// and https:// links can be checked."
    if not host or (host != "localhost" and "." not in host):
        return None, "That does not look like a valid web address. Example: https://example.com/login"
    if host.startswith(".") or host.endswith(".") or ".." in host:
        return None, "That web address is not valid. Please check the dots in the domain name."
    return (url, assumed), None


def run_scan(url, assumed):
    """Run the real model and collect everything the result page needs."""
    score = float(predict_scores([url], bundle)[0])
    verdict = verdict_from_score(score, THR_HIGH, THR_MED)
    flags, good = url_red_flags(url)
    exact = exact_training_label(url, training_lookup) if training_lookup else None
    similar = None
    if reference is not None and ref_matrix is not None:
        similar = nearest_training_urls(url, bundle, reference, ref_matrix, k=5)
    res = dict(url=url, assumed=assumed, score=score, verdict=verdict, flags=flags, good=good,
               exact=exact, similar=similar,
               summary=overview_sentence(verdict, score, flags, similar, exact),
               notes=template_notes(url), parts=url_parts(url), feats=url_features(url),
               table=None, clues=None)
    if bundle["use"] in ("features", "both"):
        res["table"] = explain_features(url, bundle)
    if bundle["use"] in ("tfidf", "both"):
        res["clues"] = explain_text(url, bundle)
    return res


LOADER_HTML = """
<div class="pg-loader"><div class="pg-spin"></div><b>Scanning URL...</b>
<span>Reading the URL text and running the model. The link is never opened.</span>
<div class="pg-scanbar"><i></i></div></div>
"""


def render_result(res):
    v, s = res["verdict"], res["score"]
    kind = {"Phishing": "phish", "Suspicious": "warn"}.get(v, "safe")
    heading, sub = {
        "safe": ("This URL is Safe!", "No phishing threats detected."),
        "phish": ("This URL is Phishing!", "This website may be dangerous and attempt to steal your data."),
        "warn": ("This URL is Suspicious", "Some warning signs were found. Be careful and do not enter personal data."),
    }[kind]
    confidence = max(s, 1 - s) * 100
    html(f"""
    <div class="pg-result pg-{kind}">
      <div>{shield_svg(kind, 132)}</div>
      <h2>{heading}</h2>
      <p class="pg-sub">{sub}</p>
      <div class="pg-urlbox">{lucide('link', 18, 'var(--accent)')}<span>{esc(res['url'])}</span></div>
      <div class="pg-chips">
        <div class="pg-chip"><small>Prediction</small><b class="ac">{VERDICT_LABEL.get(v, v)}</b></div>
        <div class="pg-chip"><small>Risk score</small><b>{s * 100:.1f} / 100</b></div>
        <div class="pg-chip"><small>Model confidence</small><b>{confidence:.1f}%</b></div>
      </div>
      <div class="pg-meter"><span class="tick" style="left:{THR_MED * 100:.0f}%"></span>
        <span class="tick" style="left:{THR_HIGH * 100:.0f}%"></span>
        <span class="dot" style="left:{min(max(s, 0), 1) * 100:.1f}%"></span></div>
      <div class="pg-meter-lbl"><span>Low risk</span><span>medium &ge; {THR_MED:.1f}</span><span>high &ge; {THR_HIGH:.1f}</span></div>
    </div>
    """)

    if res["assumed"]:
        st.info("No http:// or https:// was typed, so https:// was assumed.")

    if kind == "phish":
        st.button("Go Back & Stay Safe", key="goback", on_click=_clear_result)
    else:
        st.button("Scan another URL", key="again", on_click=_clear_result)

    # ---------- threat indicators ----------
    st.subheader("Threat indicators")
    tags = "".join(f'<div class="pg-tag-red">{esc(f)}</div>' for f in res["flags"])
    tags += "".join(f'<div class="pg-tag-green">{esc(g)}</div>' for g in res["good"])
    if not tags:
        tags = '<div class="pg-tag-green">Nothing obviously risky in the text.</div>'
    html(f'<div class="pg-tags">{tags}</div>')
    html(f'<div class="pg-panel"><h4>Analysis summary</h4><p>{esc(res["summary"])}</p></div>')
    st.caption("The score is a model estimate, not a guarantee. A low score does not prove that a site is safe.")

    # ---------- detailed explanation ----------
    st.subheader("Detailed explanation")

    with st.expander("Which training URLs does it look like?", expanded=False):
        if res["exact"] is not None:
            st.info(f"This exact URL is in the training data and is labelled **{res['exact']}**.")
        similar = res["similar"]
        if similar is not None:
            n_ph = int((similar["label"] == "phishing").sum())
            st.write(f"**{n_ph} of the {len(similar)}** most similar training URLs are labelled phishing, "
                     f"{len(similar) - n_ph} legitimate.")
            st.dataframe(similar.rename(columns={"training_url": "similar training URL",
                                                 "label": "its label in the data"}), hide_index=True)
            st.caption("Similarity is measured on character patterns (cosine similarity, 1 = identical). "
                       "The models do not copy the label of one URL. They learned patterns from all "
                       f"training URLs, so this is supporting evidence. The list is searched in a sample of "
                       f"{len(reference):,} training URLs.")
        elif res["exact"] is None:
            st.info("reference_urls.csv not found, so similar training URLs cannot be shown.")

    if res["notes"]:
        with st.expander("How much should you trust this score? (read this)", expanded=s >= THR_MED):
            st.write("The training data (PhiUSIIL) has a very narrow idea of a legitimate URL: "
                     "**https://www.name.tld** and nothing else. This URL differs from that shape:")
            for note in res["notes"]:
                st.write("- " + note)
            st.write("So a high score here can mean *'this does not look like a bare home page'* "
                     "and not *'this is phishing'*. See Analytics, 'Shortcut check'.")

    if res["table"] is not None:
        with st.expander("URL traits behind the score", expanded=True):
            table = res["table"].copy()
            table["effect_on_score"] = table["effect_on_score"].round(2)
            up = table[table["effect_on_score"] > 0.05].head(5)
            down = table[table["effect_on_score"] < -0.05].sort_values("effect_on_score").head(3)
            cols = ["meaning", "value", "typical_legit_value", "effect_on_score"]
            names = {"meaning": "trait", "value": "this URL", "typical_legit_value": "typical legitimate URL",
                     "effect_on_score": "push (log-odds)"}
            if len(up) > 0:
                st.write("**Raise the risk:**")
                st.dataframe(up[cols].rename(columns=names), hide_index=True)
            else:
                st.write("No single trait raises the risk by much.")
            if len(down) > 0:
                st.write("**Lower the risk:**")
                st.dataframe(down[cols].rename(columns=names), hide_index=True)
            st.caption("How this is computed: starting from a typical legitimate URL, the traits are "
                       "switched to this URL's values in random order (40 times) and we average how "
                       "much each switch moves the feature model's log-odds (sampled Shapley values). "
                       "Positive = towards phishing. The pushes add up to the whole score.")

    if res["clues"] is not None:
        with st.expander("Text pieces that look like phishing"):
            if res["clues"]:
                for piece, value in res["clues"]:
                    st.write(f"`{piece}`  (push: {value:.2f})")
            else:
                st.write("No text piece pushes the score towards phishing.")

    with st.expander("The URL broken into parts"):
        p = res["parts"]
        st.dataframe(pd.DataFrame({
            "part": ["Scheme", "Full domain", "Main domain", "Sub-domains", "Ending (TLD)", "Path", "Query"],
            "value": [p["scheme"], p["host"], p["main_domain"], ", ".join(p["subdomains"]) or "(none)",
                      p["tld"] or "(none)", p["path"] or "(none)", p["query"] or "(none)"]}), hide_index=True)

    with st.expander("All computed features of this URL"):
        feats = res["feats"]
        st.dataframe(pd.DataFrame({"feature": [FEATURE_TEXT[k] for k in FEATURE_NAMES],
                                   "value": [round(feats[k], 3) for k in FEATURE_NAMES]}), hide_index=True)


# ================================================================== pages
def page_dashboard():
    html(f"""
    <div class="pg-hero">
      <div class="pg-orb o1"></div><div class="pg-orb o2"></div>
      <div class="pg-shield-wrap">{shield_svg('hero', 128)}</div>
      <h1 class="pg-title">Phishing URL Detection</h1>
      <p class="pg-tag">Stay Safe. Browse Confidently.</p>
      <p class="pg-safe-note">PhishGuard only reads the text of the URL. It never opens the link.</p>
    </div>
    """)

    # ----- the ONLY URL input on the whole site -----
    with st.form("scan_form", clear_on_submit=False):
        c1, c2 = st.columns([5, 1.25])
        raw = c1.text_input("URL to scan", placeholder="Enter URL to scan...",
                            label_visibility="collapsed", key="url_input")
        go = c2.form_submit_button("Scan")

    if go:
        ok, err = validate_url(raw)
        if err:
            st.session_state["last_result"] = None
            st.error(err)
        else:
            loader = st.empty()
            loader.markdown(LOADER_HTML, unsafe_allow_html=True)
            try:
                res = run_scan(*ok)
            except Exception as e:                                   # never show a fake result
                loader.empty()
                st.session_state["last_result"] = None
                st.error(f"The scan could not be completed: {e}")
            else:
                loader.empty()
                record = {"time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"), "url": res["url"],
                          "score": round(res["score"], 4), "verdict": res["verdict"]}
                st.session_state["history"].append(record)
                if saving():
                    save_to_log(record)
                st.session_state["last_result"] = res

    if st.session_state.get("last_result"):
        render_result(st.session_state["last_result"])

    html(f"""
    <div class="pg-grid">
      <div class="pg-card"><div class="pg-ico">{lucide('zap', 26)}</div><h3>Fast Detection</h3>
        <p>Fast URL analysis. Get a risk score in seconds from the text of the link alone.</p></div>
      <div class="pg-card"><div class="pg-ico">{lucide('cpu', 26)}</div><h3>AI-Powered Analysis</h3>
        <p>Machine learning-based phishing detection trained on thousands of real phishing and legitimate URLs.</p></div>
      <div class="pg-card"><div class="pg-ico">{lucide('shieldcheck', 26)}</div><h3>Real-Time Protection</h3>
        <p>Clear security insights: which traits of the URL raised or lowered the risk, and why.</p></div>
    </div>
    <div class="pg-footer">PhishGuard &middot; URLs are treated as text only and are never opened.</div>
    """)


def get_history():
    saved = read_saved_log() if saving() else pd.DataFrame(columns=LOG_COLUMNS)
    session_df = pd.DataFrame(st.session_state["history"], columns=LOG_COLUMNS)
    return saved if len(saved) > 0 else session_df


def prep_history(df):
    d = df.copy()
    d["score"] = pd.to_numeric(d["score"], errors="coerce")
    d["Prediction"] = d["verdict"].map(VERDICT_LABEL).fillna(d["verdict"])
    d["Risk score (/100)"] = (d["score"] * 100).round(1)
    d["Confidence (%)"] = (np.maximum(d["score"], 1 - d["score"]) * 100).round(1)
    d["time"] = pd.to_datetime(d["time"], errors="coerce")
    return d.rename(columns={"time": "Scanned at", "url": "URL"})


def page_history():
    page_head("Scan History", "Every URL you have scanned, with the model's prediction and confidence.")
    raw = get_history()
    if len(raw) == 0:
        html('<div class="pg-panel"><h4>No scans yet</h4><p>Go to the Dashboard and scan a URL. '
             'It will appear here automatically.</p></div>')
        return
    d = prep_history(raw)
    counts = d["Prediction"].value_counts()
    cols = st.columns(4)
    cards = [("Total scans", len(d), "var(--text)"), ("Safe", int(counts.get("Safe", 0)), "var(--green)"),
             ("Suspicious", int(counts.get("Suspicious", 0)), "var(--amber)"),
             ("Phishing", int(counts.get("Phishing", 0)), "var(--red)")]
    for col, (label, value, color) in zip(cols, cards):
        col.markdown(stat_card(label, value, color), unsafe_allow_html=True)

    st.write("")
    f1, f2, f3 = st.columns([3, 2, 2])
    query = f1.text_input("Search history", placeholder="Search saved scans...")
    kinds = f2.multiselect("Prediction", ["Safe", "Suspicious", "Phishing"],
                           default=["Safe", "Suspicious", "Phishing"])
    order = f3.selectbox("Sort by", ["Newest first", "Oldest first", "Highest risk", "Lowest risk"])

    view = d[d["Prediction"].isin(kinds)]
    if query.strip():
        view = view[view["URL"].astype(str).str.contains(query.strip(), case=False, regex=False)]
    if order == "Newest first":
        view = view.sort_values("Scanned at", ascending=False)
    elif order == "Oldest first":
        view = view.sort_values("Scanned at", ascending=True)
    elif order == "Highest risk":
        view = view.sort_values("score", ascending=False)
    else:
        view = view.sort_values("score", ascending=True)

    st.caption(f"Showing {len(view):,} of {len(d):,} scans. Only the URL text, time, score and verdict are stored.")
    show = view[["Scanned at", "URL", "Prediction", "Confidence (%)", "Risk score (/100)"]].copy()
    show["Scanned at"] = show["Scanned at"].dt.strftime("%Y-%m-%d %H:%M:%S")
    st.dataframe(show, hide_index=True, column_config={
        "Confidence (%)": st.column_config.ProgressColumn("Confidence (%)", min_value=0, max_value=100, format="%.1f"),
    })
    b1, b2, _ = st.columns([2, 2, 5])
    b1.download_button("Download as CSV", show.to_csv(index=False).encode("utf-8"),
                       file_name="phishguard_history.csv", mime="text/csv")
    b2.button("Clear history", on_click=clear_history, key="clear_hist")


def style_chart(chart, height=280):
    t = theme()
    return (chart.properties(height=height)
            .configure(background="transparent")
            .configure_view(strokeWidth=0)
            .configure_axis(labelColor=t["muted"], titleColor=t["muted"], gridColor=t["grid"], domainColor=t["grid"])
            .configure_legend(labelColor=t["text"], titleColor=t["muted"]))


def tld_of(u):
    try:
        host = urlparse(u).hostname or ""
    except ValueError:
        return ""
    return host.rsplit(".", 1)[-1] if "." in host else ""


def analytics_overview():
    raw = get_history()
    if len(raw) == 0:
        html('<div class="pg-panel"><h4>No scan data yet</h4><p>Scan a few URLs on the Dashboard and your '
             'statistics will appear here. Nothing on this page is made up.</p></div>')
        return
    t = theme()
    d = prep_history(raw)
    counts = d["Prediction"].value_counts()
    total = len(d)
    n_safe, n_sus, n_ph = (int(counts.get(k, 0)) for k in ["Safe", "Suspicious", "Phishing"])
    cols = st.columns(4)
    for col, (label, value, color) in zip(cols, [("Total URLs scanned", total, "var(--text)"),
                                                 ("Safe URLs detected", n_safe, "var(--green)"),
                                                 ("Suspicious URLs", n_sus, "var(--amber)"),
                                                 ("Phishing URLs detected", n_ph, "var(--red)")]):
        col.markdown(stat_card(label, value, color), unsafe_allow_html=True)
    st.write("")

    palette = alt.Scale(domain=["Safe", "Suspicious", "Phishing"], range=[t["green"], t["amber"], t["red"]])
    left, right = st.columns(2)
    with left:
        st.subheader("Detection distribution")
        dist = counts.rename_axis("Prediction").reset_index(name="count")
        donut = alt.Chart(dist).mark_arc(innerRadius=62, stroke="transparent").encode(
            theta="count:Q", color=alt.Color("Prediction:N", scale=palette),
            tooltip=["Prediction", "count"])
        st.altair_chart(style_chart(donut))
    with right:
        st.subheader("Scan activity over time")
        dd = d.dropna(subset=["Scanned at"]).copy()
        dd["Date"] = dd["Scanned at"].dt.strftime("%Y-%m-%d")
        act = dd.groupby(["Date", "Prediction"]).size().reset_index(name="scans")
        bars = alt.Chart(act).mark_bar(cornerRadiusTopLeft=5, cornerRadiusTopRight=5).encode(
            x=alt.X("Date:O", title=None), y=alt.Y("scans:Q", title="scans"),
            color=alt.Color("Prediction:N", scale=palette), tooltip=["Date", "Prediction", "scans"])
        st.altair_chart(style_chart(bars))

    st.subheader("Threat statistics")
    flagged = d[d["Prediction"].isin(["Phishing", "Suspicious"])]
    s1, s2, s3, s4 = st.columns(4)
    s1.markdown(stat_card("Phishing rate", f"{100 * n_ph / total:.1f}%", "var(--red)"), unsafe_allow_html=True)
    s2.markdown(stat_card("Average risk score", f"{d['Risk score (/100)'].mean():.1f}"), unsafe_allow_html=True)
    s3.markdown(stat_card("Highest risk score", f"{d['Risk score (/100)'].max():.1f}", "var(--amber)"),
                unsafe_allow_html=True)
    s4.markdown(stat_card("Flagged URLs", len(flagged), "var(--accent)"), unsafe_allow_html=True)
    st.write("")
    l2, r2 = st.columns(2)
    with l2:
        st.write("**Risk score distribution**")
        hist = alt.Chart(d.dropna(subset=["score"])).mark_bar(color=t["accent"], cornerRadiusTopLeft=4,
                                                              cornerRadiusTopRight=4).encode(
            x=alt.X("Risk score (/100):Q", bin=alt.Bin(maxbins=20)), y=alt.Y("count():Q", title="scans"))
        st.altair_chart(style_chart(hist, 240))
    with r2:
        st.write("**Endings (TLDs) of flagged URLs**")
        tlds = flagged["URL"].map(tld_of)
        tlds = tlds[tlds != ""].value_counts().head(8).rename_axis("TLD").reset_index(name="flagged URLs")
        if len(tlds) == 0:
            st.caption("No flagged URLs yet.")
        else:
            tb = alt.Chart(tlds).mark_bar(color=t["red"], cornerRadiusEnd=5).encode(
                y=alt.Y("TLD:N", sort="-x", title=None), x=alt.X("flagged URLs:Q"), tooltip=["TLD", "flagged URLs"])
            st.altair_chart(style_chart(tb, 240))


def analytics_models():
    st.header("Feature distributions")
    t = theme()
    sample_path = BASE / "data" / "sample_urls.csv"
    if sample_path.exists():
        sample = load_csv(sample_path).copy()
        sample["class"] = sample["is_phish"].map({0: "legitimate", 1: "phishing"})
        st.write(f"A random sample of {len(sample):,} URLs from the PhiUSIIL dataset.")
        choice = st.selectbox("Pick a feature", FEATURE_NAMES, format_func=lambda k: FEATURE_TEXT[k])
        upper = sample[choice].quantile(0.99)          # cut the extreme 1% so the plot is readable
        fig, ax = plt.subplots(figsize=(7, 3.5))
        fig.patch.set_alpha(0)
        ax.set_facecolor("none")
        for name, color in [("legitimate", t["cyan"]), ("phishing", t["red"])]:
            values = sample.loc[sample["class"] == name, choice].clip(upper=upper)
            ax.hist(values, bins=30, alpha=0.6, density=True, label=name, color=color)
        ax.set_xlabel(FEATURE_TEXT[choice] + " (top 1% cut off)", color=t["muted"])
        ax.set_ylabel("density", color=t["muted"])
        ax.tick_params(colors=t["muted"])
        for sp in ax.spines.values():
            sp.set_color(t["muted"])
            sp.set_alpha(0.35)
        leg = ax.legend(facecolor="none", edgecolor=t["muted"])
        for txt in leg.get_texts():
            txt.set_color(t["text"])
        st.pyplot(fig, transparent=True)
        st.write("Average of each feature by class")
        means = sample.groupby("class")[FEATURE_NAMES].mean().T.round(3)
        means.index = [FEATURE_TEXT[k] for k in means.index]
        st.dataframe(means)
    else:
        st.info("data/sample_urls.csv not found.")

    st.header("Model results")
    show_csv_if_exists(BASE / "results" / "url_model_comparison.csv", "URL-text models (5-fold cross-validation)")
    show_csv_if_exists(BASE / "results" / "threshold_table.csv", "Choosing the alert threshold")
    show_csv_if_exists(BASE / "results" / "robustness_table.csv", "Robustness: phishing URLs changed to evade the model")
    show_csv_if_exists(BASE / "results" / "feature_ranking_url_text.csv", "Which URL-text features carry the most information")
    show_csv_if_exists(BASE / "results" / "template_share.csv", "What a 'legitimate' URL looks like in the training data")
    show_csv_if_exists(BASE / "results" / "shortcut_check.csv", "Shortcut check: how much of the score is just the URL's shape?")
    show_csv_if_exists(BASE / "results" / "realworld_sanity.csv",
                       "Sanity check on well-known real websites (small, hand-picked, illustrative)")
    col1, col2 = st.columns(2)
    with col1:
        show_image_if_exists(BASE / "results" / "confusion_roc_final.png", "Final model, out-of-fold predictions")
    with col2:
        show_image_if_exists(ROOT / "results" / "topk_curve.png", "How many features are needed (Mining Lead)")


def analytics_clusters():
    st.header("Cluster explorer")
    st.write("K-means groups of phishing URLs found by the Mining Lead (3 loose groups, "
             "silhouette 0.245, so the groups overlap).")
    cluster_path = ROOT / "results" / "cluster_profiles.csv"
    if cluster_path.exists():
        clusters = load_csv(cluster_path)
        pick = st.selectbox("Cluster", clusters["cluster_name"].tolist())
        row = clusters[clusters["cluster_name"] == pick].iloc[0]
        share = 100 * row["size"] / clusters["size"].sum()
        st.write(f"**{int(row['size']):,} phishing URLs** ({share:.1f}% of phishing URLs)")
        show_cols = ["URLLength", "DomainLength", "NoOfSubDomain", "NoOfDegitsInURL",
                     "SpacialCharRatioInURL", "IsHTTPS"]
        st.write("Average values (all clusters side by side)")
        st.dataframe(clusters.set_index("cluster_name")[show_cols].T)
        st.write("Most common endings (TLDs): " + str(row["top_TLDs"]))
        st.write("Example URLs (shown as text only):")
        for u in str(row["example_urls"]).split(" | "):
            st.code(u, language=None)
        show_image_if_exists(ROOT / "results" / "clusters_pca.png", "Clusters in a 2D PCA view")
    else:
        st.info("results/cluster_profiles.csv not found. Put the Mining Lead results folder "
                "next to the product folder.")


def analytics_research():
    st.header("Research questions")
    st.write("Each question is answered with the method we used and the result tables from the project.")
    for rq in RESEARCH_QUESTIONS:
        with st.expander(rq["question"], expanded=False):
            st.write("**How we studied it:** " + rq["how"])
            st.write("**What the results show:** " + rq["answer"])
            for path, title in rq["tables"]:
                show_csv_if_exists(path, title)
            for path, caption in rq["images"]:
                show_image_if_exists(path, caption)


def page_analytics():
    page_head("Analytics", "Your scan statistics, plus the model results and research behind PhishGuard.")
    t1, t2, t3, t4 = st.tabs(["Scan overview", "Data & model results", "Cluster explorer", "Research questions"])
    with t1:
        analytics_overview()
    with t2:
        analytics_models()
    with t3:
        analytics_clusters()
    with t4:
        analytics_research()


def page_settings():
    page_head("Settings", "Appearance, privacy and the detection thresholds used by the model.")
    st.subheader("Appearance")
    st.write("Use the **Dark mode** switch at the bottom of the sidebar to change between dark and light.")

    st.subheader("History & privacy")
    st.checkbox("Save checks to a history file", value=saving(), key="save_pref_widget", on_change=_set_saving,
                help="Keeps the count across visits. Stores only URL text, time, score and verdict.")
    saved_n = len(read_saved_log()) if saving() else 0
    a, b = st.columns(2)
    a.markdown(stat_card("Checked this session", len(st.session_state["history"])), unsafe_allow_html=True)
    b.markdown(stat_card("Saved in total", saved_n if saving() else "off"), unsafe_allow_html=True)
    st.write("")
    st.button("Clear history", on_click=clear_history, key="clear_settings")

    st.subheader("Detection model")
    c1, c2, c3 = st.columns(3)
    c1.metric("Scoring model in use", str(bundle["use"]))
    c2.metric("Medium alert threshold", f"{THR_MED:.2f}")
    c3.metric("High alert threshold", f"{THR_HIGH:.2f}")
    st.caption("Thresholds are saved by the training notebook in models/config.json. "
               "Scores at or above the medium threshold are 'Suspicious', at or above the high threshold 'Phishing'.")


def page_help():
    page_head("Help & Support", "How PhishGuard works, what the score means and where it can be wrong.")
    html("""
    <div class="pg-grid" style="margin-top:6px">
      <div class="pg-card"><h3>1. Paste a URL</h3><p>Open the Dashboard and enter a link in the scanner.</p></div>
      <div class="pg-card"><h3>2. The text is analysed</h3><p>Length, digits, special characters, sub-domains and character patterns are read. The link is never opened.</p></div>
      <div class="pg-card"><h3>3. Read the result</h3><p>You get a prediction, a risk score, the model's confidence and the traits behind it.</p></div>
    </div>
    """)
    st.subheader("Frequently asked questions")
    with st.expander("Does PhishGuard visit the website?"):
        st.write("No. Safety rule: URLs are treated as text only and are never opened.")
    with st.expander("What do the risk score and confidence mean?"):
        st.write("The risk score is the model's estimated chance (0 to 100) that the URL is phishing. "
                 "Model confidence is how far the score is from a 50/50 guess. "
                 f"Scores of {THR_MED * 100:.0f} or more are Suspicious and {THR_HIGH * 100:.0f} or more are Phishing.")
    with st.expander("Why can a harmless link get a high score?"):
        st.write("In the training data every legitimate URL has the shape https://www.name.tld, so any other "
                 "shape (http://, no www., a path) raises the score. Open the Analytics page, "
                 "'Data & model results', to see the shortcut check.")
    with st.expander("Is a low score a guarantee that the site is safe?"):
        st.write("No. The score is only an estimate. Do not use it as the only protection.")

    st.subheader("About PhishGuard")
    st.write("PhishGuard is a DS-311 Data Mining project. It reads only the text of a URL "
             "(length, digits, special characters, sub-domains, character patterns) and gives a risk score.")
    st.write(f"Scoring model in use: **{bundle['use']}**")
    st.subheader("Limits you should know")
    st.write(
        "- The training data (PhiUSIIL) has mostly short home-page URLs as legitimate examples, "
        "so long but harmless links (for example a deep link on a big site) can get a higher score.\n"
        "- In this dataset every legitimate URL has the exact shape https://www.name.tld with no path, "
        "no query and no trailing slash, so any other shape (http://, no www., a path) raises the score a lot. "
        "Much of the very high cross-validation score comes from this shape and not from real phishing clues.\n"
        "- Phishers can change their URLs to avoid detection. See the robustness table in Analytics.\n"
        "- The score is only an estimate. Do not use it as the only protection."
    )


# ================================================================== layout: sidebar + routing
NAV = ["Dashboard", "Scan History", "Analytics", "Settings", "Help & Support"]
PAGES = {"Dashboard": page_dashboard, "Scan History": page_history, "Analytics": page_analytics,
         "Settings": page_settings, "Help & Support": page_help}

with st.sidebar:
    html(f"""
    <div class="pg-logo">{shield_svg('hero', 42)}
      <div><b>PhishGuard</b><span>AI-Powered Phishing URL Detection</span></div></div>
    """)
    page = st.radio("Navigation", NAV, key="nav", label_visibility="collapsed")
    html('<div class="pg-spacer"></div>')
    st.toggle("Dark mode", value=True, key="dark_mode")

inject_css()
PAGES[page]()
