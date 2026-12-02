"""PhishGuard — AI Phishing URL Detector.

Netflix-inspired cybersecurity dashboard.  URLs are treated as text only; no
network request is ever made to a submitted URL.
"""
from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT, ROOT / "app"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from app.explanations import (  # noqa: E402
    explanation_figure, history_html, result_html, signal_cards, text_pieces_html,
)
from app.predictor import load_metadata, load_predictor  # noqa: E402
from app.url_features import (  # noqa: E402
    FEATURE_TEXT, features_table, split_url, validate_url_input,
)
from app.utils import (  # noqa: E402
    esc, footer, image_data_uri, inject_css, num, pct, read_csv, read_json,
)

st.set_page_config(
    page_title="PhishGuard — AI Phishing URL Detector",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="collapsed",
)
inject_css()

RED, TEAL, BLUE, AMBER = "#E50914", "#2BD9A4", "#5B8DEF", "#FFB020"
DARK_LAYOUT = dict(
    template="plotly_dark",
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font=dict(family="Inter, sans-serif", color="#D6D6E0", size=11),
    margin=dict(l=10, r=14, t=42, b=40),
    hoverlabel=dict(bgcolor="#1B1B22", font_color="#F5F5F7", bordercolor="#33333E"),
)


@st.cache_resource(show_spinner=False)
def get_predictor():
    return load_predictor()


try:
    PREDICTOR = get_predictor()
except Exception as exc:  # pragma: no cover - deployment guard
    st.error("The trained model bundle is missing. Run `python run.py finalize` first.\n\n"
             f"Details: {exc}")
    st.stop()

META = load_metadata()


# ---------------------------------------------------------------------------
# Data helpers
# ---------------------------------------------------------------------------
def _load_all():
    return {
        "split": read_json("results/reports/split_report.json"),
        "eda": read_json("results/metrics/eda_summary.json"),
        "quality": read_json("results/reports/data_quality_report.json"),
        "test": read_json("results/metrics/final_test_metrics.json"),
        "rq1_answer": read_json("results/research_questions/rq1_answer.json"),
        "rq3_answer": read_json("results/research_questions/rq3_answer.json"),
        "cluster_answer": read_json("results/research_questions/clustering_answer.json"),
        "model_zoo": read_csv("results/tables/model_comparison.csv"),
        "configs": read_csv("results/tables/feature_config_comparison.csv"),
        "rq1": read_csv("results/research_questions/rq1_feature_count.csv"),
        "rq1_rank": read_csv("results/research_questions/rq1_feature_ranking.csv"),
        "rq2": read_csv("results/research_questions/rq2_model_comparison.csv"),
        "rq3": read_csv("results/research_questions/rq3_transformations_with_combined.csv"),
        "threshold": read_csv("results/metrics/final_threshold_table.csv"),
        "clusters": read_csv("results/research_questions/clustering_profiles_compact.csv"),
        "candidates": read_csv("results/tables/final_candidate_comparison.csv"),
    }


DATA = _load_all()


def section(kicker: str, title: str, caption: str = "") -> None:
    st.markdown(
        f'<div class="section-kicker">{esc(kicker)}</div>'
        f'<div class="section-title">{esc(title)}</div>'
        + (f'<div class="pg-muted" style="margin-bottom:.8rem;">{esc(caption)}</div>' if caption else ""),
        unsafe_allow_html=True,
    )


def show_figure(name: str, caption: str = "") -> None:
    uri = image_data_uri(name)
    if not uri:
        st.caption(f"Figure not generated yet: {name}")
        return
    cap = f'<figcaption class="pg-muted">{esc(caption)}</figcaption>' if caption else ""
    st.markdown(
        f'<figure class="pg-figure"><img src="{uri}" alt="{esc(caption or name)}" '
        f'loading="lazy">{cap}</figure>',
        unsafe_allow_html=True,
    )


def hero() -> None:
    test = DATA["test"]
    recall = test.get("recall", META.get("test", {}).get("recall", 0))
    auc = test.get("roc_auc", META.get("test", {}).get("roc_auc", 0))
    st.markdown(f"""
<div class="pg-hero">
  <div class="pg-title">PHISH<span>GUARD</span></div>
  <div class="pg-sub">
    An AI-powered phishing URL detector that reads <b>only the characters you paste</b>.
    No page visits. No scripts. No DNS lookups. Just a calibrated risk signal from a
    model trained on 235,370 real PhiUSIIL URLs.
  </div>
  <div class="pg-badges">
    <span class="pg-badge red">URL-only inference</span>
    <span class="pg-badge green">Test recall {pct(recall)}</span>
    <span class="pg-badge">ROC-AUC {auc:.4f}</span>
    <span class="pg-badge">45 offline features</span>
    <span class="pg-badge">Zero network requests</span>
  </div>
</div>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Scanner
# ---------------------------------------------------------------------------
EXAMPLES = [
    ("Legit homepage", "https://www.google.com"),
    ("Legit deep link (edge case)", "https://github.com/openai/openai-python"),
    ("Lookalike login", "http://www.paypal.com.verify-account.secure-login.tk/session"),
    ("IP + credentials", "http://192.168.4.21/account/login/verify?session=8f3a2c"),
]


def _run_scan(raw: str) -> None:
    ok, url, message = validate_url_input(raw)
    if not ok:
        st.session_state.scan_error = message
        return
    try:
        pred = PREDICTOR.predict(url)
        explanation = PREDICTOR.explain_features(url)
        pieces = PREDICTOR.explain_text(url)
        feats = PREDICTOR.feature_table(url)
    except Exception as exc:
        st.session_state.scan_error = f"Could not analyse that URL: {exc}"
        return
    st.session_state.scan_error = None
    st.session_state.last = {
        "pred": pred,
        "explanation": explanation,
        "pieces": pieces,
        "features": feats,
        "assumed": message,
        "at": datetime.now().strftime("%H:%M:%S"),
    }
    verdict = "PHISHING" if pred.classification == "phishing" else "NO SIGNALS"
    history = st.session_state.setdefault("history", [])
    history.insert(0, {
        "url": pred.url,
        "verdict": verdict,
        "classification": pred.classification,
        "probability": pred.probability,
        "risk": pred.risk_label,
        "at": datetime.now().strftime("%H:%M:%S"),
    })
    del history[25:]
    st.toast("Scan complete — URL never opened.", icon="🛡️")


def _url_anatomy(url: str) -> str:
    p = split_url(url)
    items = [
        ("Scheme", p["scheme"] or "—"),
        ("Host", p["host"] or "—"),
        ("Port", p["port"] or "default"),
        ("Path", p["path"] or "—"),
        ("Query", p["query"] or "—"),
        ("Fragment", p["fragment"] or "—"),
    ]
    cells = "".join(
        f'<div style="padding:.55rem .65rem;border:1px solid #2A2A33;border-radius:12px;background:rgba(255,255,255,.02);">'
        f'<div class="pg-muted" style="font-size:.65rem;text-transform:uppercase;letter-spacing:.12em;">{esc(k)}</div>'
        f'<div class="pg-mono" style="margin-top:.15rem;color:#EDEDF3;">{esc(v)}</div></div>'
        for k, v in items
    )
    return f'<div style="display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:.5rem;">{cells}</div>'


def render_scanner() -> None:
    st.session_state.setdefault("history", [])
    # Apply an example chosen on the previous run before the text widget exists.
    pending = st.session_state.pop("_pending_url", None)
    if pending is not None:
        st.session_state.url_text = pending
    auto = st.session_state.pop("_auto_scan", False)

    section("Scanner", "Check a URL before you click",
            "Paste a link. PhishGuard reads it as a string and scores the URL shape, tokens and character patterns.")
    with st.form("scan_form", border=False):
        c1, c2 = st.columns([6.2, 1.25], vertical_alignment="bottom")
        with c1:
            raw = st.text_input(
                "URL to analyse",
                key="url_text",
                placeholder="https://example.com/login",
                label_visibility="collapsed",
            )
        with c2:
            submitted = st.form_submit_button("Analyze URL")

    st.caption("Try an example — shown as text, never opened:")
    cols = st.columns(4)
    for col, (label, ex) in zip(cols, EXAMPLES):
        if col.button(label, key=f"ex_{label}", help=ex):
            st.session_state._pending_url = ex
            st.session_state._auto_scan = True
            st.rerun()

    if submitted or auto:
        _run_scan(st.session_state.get("url_text", ""))
    if st.session_state.get("scan_error"):
        st.error(st.session_state["scan_error"])
    last = st.session_state.get("last")
    if not last:
        st.markdown("""
<div class="pg-card" style="margin-top:1rem;">
  <div class="section-kicker">Awaiting signal</div>
  <h3 style="margin:.2rem 0 .35rem;">Your threat scan will appear here</h3>
  <div class="pg-muted">
    PhishGuard combines 45 URL-string features with a gradient-boosted model and a character
    n-gram model. It never opens the link, follows redirects, or loads page content.
    Paste a URL above, or choose an example.
  </div>
  <div class="result-meta" style="margin-top:.9rem;">
    <span class="meta-pill">Phishing probability</span>
    <span class="meta-pill">Risk band</span>
    <span class="meta-pill">Feature-level explanation</span>
    <span class="meta-pill">Session history</span>
  </div>
</div>
""", unsafe_allow_html=True)
        return

    pred = last["pred"]
    st.markdown(result_html(pred), unsafe_allow_html=True)
    if last.get("assumed"):
        st.caption(last["assumed"])

    f = last["features"].set_index("feature")["value"]
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("URL length", f"{int(f.get('url_length', 0))} chars")
    m2.metric("Sub-domains", f"{int(f.get('num_subdomains', 0))}")
    m3.metric("HTTPS", "Yes" if f.get("is_https", 0) else "No")
    m4.metric("Suspicious words", f"{int(f.get('num_suspicious_words', 0))}")

    left, right = st.columns([1.15, 1])
    with left:
        with st.container(border=True):
            st.plotly_chart(
                explanation_figure(last["explanation"]),
                config={"displayModeBar": False},
                width="stretch",
            )
            st.markdown(signal_cards(last["explanation"]), unsafe_allow_html=True)
    with right:
        with st.container(border=True):
            st.markdown('<div class="section-kicker">URL anatomy</div>'
                        '<h3 style="margin:.1rem 0 .6rem;">What the model saw</h3>', unsafe_allow_html=True)
            st.markdown(_url_anatomy(pred.url), unsafe_allow_html=True)
            st.markdown('<div style="height:.7rem"></div><div class="section-kicker">Character n-gram evidence</div>'
                        '<div class="pg-muted" style="margin:.35rem 0 .5rem;">Pieces that pushed the text model toward phishing.</div>',
                        unsafe_allow_html=True)
            st.markdown(text_pieces_html(last["pieces"]), unsafe_allow_html=True)
            st.markdown('<div style="height:.7rem"></div><div class="section-kicker">Suspicious characters</div>',
                        unsafe_allow_html=True)
            flags = []
            for cond, label in [
                (f.get("num_at", 0) > 0, "@ in URL"),
                (f.get("num_percent", 0) > 0, "percent encoding"),
                (f.get("has_punycode", 0) > 0, "punycode / non-ASCII"),
                (f.get("is_ip", 0) > 0, "raw IP host"),
                (f.get("num_digits", 0) >= 6, "digit-heavy"),
                (f.get("num_hyphens_in_host", 0) >= 2, "hyphen-heavy host"),
                (f.get("is_shortener", 0) > 0, "link shortener"),
            ]:
                if cond:
                    flags.append(label)
            if flags:
                st.markdown('<div class="result-meta">' + "".join(
                    f'<span class="meta-pill red">{esc(x)}</span>' for x in flags) + "</div>",
                    unsafe_allow_html=True)
            else:
                st.markdown('<div class="pg-muted">No high-signal character flags were found.</div>',
                            unsafe_allow_html=True)

    if pred.template_notes:
        st.warning(
            "**Distribution warning.** The PhiUSIIL legitimate class is unusually narrow "
            "(mostly bare `https://www.domain` home pages). This URL differs from that shape:\n\n"
            + "\n".join(f"- {n}" for n in pred.template_notes)
            + "\n\nA high score here can mean *'this does not look like a bare home page'* rather than "
              "*'this is definitely phishing'*. Treat the score as one signal, not a verdict.",
            icon="⚠️",
        )

    with st.expander("All 45 URL features used by the model", icon=":material/tune:"):
        show = last["features"].copy()
        show["meaning"] = show["feature"].map(FEATURE_TEXT).fillna(show["feature"])
        st.dataframe(show[["meaning", "feature", "value"]], hide_index=True, width="stretch")
        st.caption("These values are computed from the URL string only. No page content, cookies or network metadata are used.")

    with st.expander("Security recommendations", icon=":material/security:"):
        if pred.classification == "phishing":
            st.markdown("""
- **Do not enter** passwords, card numbers, bank details or one-time codes.
- Close the page. Open the organisation's official app or type its known domain yourself.
- Report the URL to your bank, IT helpdesk or a national phishing reporting service.
- If you already entered credentials, change the password and enable multi-factor authentication.
""")
        else:
            st.markdown("""
- A low score is **not proof of safety**; verify the domain independently.
- Prefer bookmarks or official apps for banking, email and payments.
- Check the domain character-by-character; lookalike letters can be hard to spot.
- Never share one-time codes, even with someone claiming to be support staff.
""")

    with st.expander("This session's scan history", icon=":material/history:"):
        st.markdown(history_html(st.session_state["history"]), unsafe_allow_html=True)
        if st.button("Clear history", key="clear_history"):
            st.session_state["history"] = []
            st.session_state.pop("last", None)
            st.rerun()


# ---------------------------------------------------------------------------
# Dashboard
# ---------------------------------------------------------------------------
def _donut() -> go.Figure:
    eda = DATA["eda"]
    counts = eda.get("class_counts", {"Legitimate": 134850, "Phishing": 100520})
    labels = list(counts.keys())
    values = list(counts.values())
    fig = go.Figure(go.Pie(
        labels=labels, values=values, hole=0.62,
        marker=dict(colors=[BLUE, RED], line=dict(color="#08080B", width=3)),
        textinfo="percent", textfont=dict(color="#F5F5F7", size=12),
        hovertemplate="<b>%{label}</b><br>%{value:,} URLs<extra></extra>",
    ))
    fig.update_layout(**DARK_LAYOUT, height=290, showlegend=True,
                      legend=dict(orientation="h", y=-0.08, x=0.5, xanchor="center"),
                      annotations=[dict(text="235k<br><span style='font-size:9px'>URLs</span>",
                                        x=0.5, y=0.5, showarrow=False,
                                        font=dict(size=22, color="#F5F5F7"))])
    return fig


def _model_zoo_chart(df: pd.DataFrame) -> go.Figure:
    d = df.sort_values("val_pr_auc", ascending=True).tail(14)
    fig = go.Figure()
    fig.add_trace(go.Bar(y=d["model"], x=d["val_pr_auc"], orientation="h",
                         name="PR-AUC", marker_color=RED,
                         hovertemplate="%{y}<br>PR-AUC %{x:.4f}<extra></extra>"))
    fig.add_trace(go.Bar(y=d["model"], x=d["val_recall"], orientation="h",
                         name="Recall", marker_color=BLUE, opacity=0.85,
                         hovertemplate="%{y}<br>Recall %{x:.4f}<extra></extra>"))
    fig.update_layout(**DARK_LAYOUT, barmode="group", height=460,
                      xaxis=dict(range=[0.5, 1.01], gridcolor="#23232B", title="Validation score"),
                      yaxis=dict(tickfont=dict(size=9)),
                      legend=dict(orientation="h", y=1.06, x=0))
    return fig


def _rq1_chart(df: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df["n_features"], y=df["cv_roc_auc_mean"],
                             mode="lines+markers", name="5-fold CV ROC-AUC",
                             line=dict(color=RED, width=3), marker=dict(size=8)))
    fig.add_trace(go.Scatter(x=df["n_features"], y=df["val_roc_auc"],
                             mode="lines+markers", name="Validation ROC-AUC",
                             line=dict(color=BLUE, width=3), marker=dict(size=8)))
    fig.add_trace(go.Scatter(x=df["n_features"], y=df["val_recall"],
                             mode="lines+markers", name="Validation recall",
                             line=dict(color=TEAL, width=2, dash="dot"), marker=dict(size=7)))
    fig.update_layout(**DARK_LAYOUT, height=360,
                      xaxis=dict(title="Number of URL-text features", gridcolor="#23232B"),
                      yaxis=dict(title="Score", range=[0.65, 1.01], gridcolor="#23232B"),
                      legend=dict(orientation="h", y=1.08, x=0))
    return fig


def _config_chart(df: pd.DataFrame) -> go.Figure:
    d = df.sort_values("val_pr_auc", ascending=True)
    fig = go.Figure()
    fig.add_trace(go.Bar(y=d["configuration"], x=d["val_roc_auc"], orientation="h",
                         name="ROC-AUC", marker_color=BLUE))
    fig.add_trace(go.Bar(y=d["configuration"], x=d["val_pr_auc"], orientation="h",
                         name="PR-AUC", marker_color=RED))
    fig.update_layout(**DARK_LAYOUT, barmode="group", height=380,
                      xaxis=dict(range=[0.8, 1.005], gridcolor="#23232B"),
                      yaxis=dict(tickfont=dict(size=9)),
                      legend=dict(orientation="h", y=1.08, x=0))
    return fig


def _rq3_chart(df: pd.DataFrame) -> go.Figure:
    flag = "preserves_registered_domain" if "preserves_registered_domain" in df.columns else "preserves_host"
    d = df[df[flag] == True].sort_values("evasion_rate", ascending=True)  # noqa: E712
    fig = go.Figure(go.Bar(y=d["transformation"], x=100 * d["evasion_rate"], orientation="h",
                           marker_color=[RED if v > 0.2 else AMBER if v > 0.08 else TEAL
                                         for v in d["evasion_rate"]],
                           hovertemplate="%{y}<br>Evasion %{x:.1f}%<extra></extra>"))
    fig.update_layout(**DARK_LAYOUT, height=430,
                      xaxis=dict(title="Evasion rate (%)", gridcolor="#23232B"),
                      yaxis=dict(tickfont=dict(size=9)))
    return fig


def _ranking_chart(df: pd.DataFrame, n: int = 15) -> go.Figure:
    d = df.head(n).iloc[::-1]
    fig = go.Figure(go.Bar(x=d["rf_importance_norm"], y=d["feature"], orientation="h",
                           marker_color=[RED if i < 5 else "#8E0007" for i in range(len(d))],
                           hovertemplate="%{y}<br>RF importance %{x:.3f}<extra></extra>"))
    fig.update_layout(**DARK_LAYOUT, height=420,
                      xaxis=dict(title="Random-forest importance (normalised)", gridcolor="#23232B"),
                      yaxis=dict(tickfont=dict(size=9)))
    return fig


def render_dashboard() -> None:
    section("Threat intelligence", "The dataset at a glance",
            "Everything here is computed from the cleaned PhiUSIIL data and the frozen evaluation results.")
    eda = DATA["eda"]
    split = DATA["split"]
    test = DATA["test"]
    total = eda.get("rows", split.get("total", {}).get("rows", 0))
    pct_phish = eda.get("class_counts", {}).get("Phishing", 0) / max(total, 1) * 100
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("URLs analysed", num(total), "deduped")
    c2.metric("Phishing share", f"{pct_phish:.1f}%", "of corpus")
    c3.metric("Test recall", pct(test.get("recall", 0)), "phishing")
    c4.metric("Test precision", pct(test.get("precision", 0)), "phishing")
    c5.metric("ROC-AUC", f"{test.get('roc_auc', 0):.4f}", "one-shot")

    left, right = st.columns([0.9, 1.1])
    with left:
        st.plotly_chart(_donut(), config={"displayModeBar": False}, width="stretch")
    right = st.container(border=True)
    with right:
        st.markdown('<div class="section-kicker">What separates the classes</div>'
                    '<h3 style="margin:.1rem 0 .6rem;">URL-length evidence</h3>', unsafe_allow_html=True)
        ul = eda.get("url_length", {})
        fig = go.Figure(go.Bar(
            x=["Legitimate", "Phishing"],
            y=[ul.get("legitimate_median", 26), ul.get("phishing_median", 34)],
            marker_color=[BLUE, RED], width=0.45,
            text=[f"{ul.get('legitimate_median', 26):.0f} chars", f"{ul.get('phishing_median', 34):.0f} chars"],
            textposition="outside", hovertemplate="%{x}<br>Median %{y} chars<extra></extra>",
        ))
        fig.update_layout(**DARK_LAYOUT, height=260,
                          yaxis=dict(title="Median URL length", gridcolor="#23232B"),
                          xaxis=dict(title=""))
        st.plotly_chart(fig, config={"displayModeBar": False}, width="stretch")

    tabs = st.tabs(["Distributions", "Model zoo", "Feature ranking", "Clusters"])
    with tabs[0]:
        c1, c2 = st.columns(2)
        with c1:
            show_figure("03_url_length_distribution.png", "URL length by class")
        with c2:
            show_figure("05_https_by_class.png", "HTTPS usage by class")
        c3, c4 = st.columns(2)
        with c3:
            show_figure("08_suspicious_tokens.png", "Suspicious-token over-representation")
        with c4:
            show_figure("10_feature_distributions.png", "Key feature distributions")
    with tabs[1]:
        zoo = DATA["model_zoo"]
        if not zoo.empty:
            st.plotly_chart(_model_zoo_chart(zoo), config={"displayModeBar": False}, width="stretch")
            show = zoo.sort_values("val_pr_auc", ascending=False).head(12).copy()
            cols = ["model", "train_rows_cv", "cv_roc_auc_mean", "val_roc_auc",
                    "val_pr_auc", "val_precision", "val_recall", "val_f1"]
            show = show[[c for c in cols if c in show.columns]]
            st.dataframe(show, hide_index=True, width="stretch")
            st.caption("Model zoo runs on a stratified 50,000-row training sample; SVM and the combined model use smaller, disclosed samples.")
        else:
            st.caption("Model comparison not generated yet.")
    with tabs[2]:
        rank = DATA["rq1_rank"]
        if not rank.empty:
            st.plotly_chart(_ranking_chart(rank, 15), config={"displayModeBar": False}, width="stretch")
            st.dataframe(rank[["feature", "mutual_information", "chi2", "rf_importance",
                               "average_rank", "consensus_rank"]].head(20),
                         hide_index=True, width="stretch")
        else:
            st.caption("Feature ranking not generated yet.")
    with tabs[3]:
        cl = DATA["clusters"]
        if not cl.empty:
            st.dataframe(cl, hide_index=True, width="stretch")
            show_figure("15_clusters_pca.png", "K-means clusters of phishing URLs in a 2D PCA view")
            st.caption("Clusters are descriptive patterns, not ground-truth phishing campaign categories.")
        else:
            st.caption("Clustering results not generated yet.")


# ---------------------------------------------------------------------------
# Model lab
# ---------------------------------------------------------------------------
def render_model_lab() -> None:
    section("Model lab", "How PhishGuard was built and tested",
            "Train/validation/test separation, leakage control, threshold selection and one-shot test evaluation.")
    test = DATA["test"]
    meta = META
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Selected model", meta.get("selected_model", "—").replace(" (URL-text features)", ""))
    c2.metric("Threshold", f"{meta.get('threshold', 0):.2f}", "F2 on validation")
    c3.metric("Features", str(meta.get("n_features", 45)), "URL-string only")
    c4.metric("Seed", str(meta.get("data", {}).get("seed", 42)), "reproducible")

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Accuracy", pct(test.get("accuracy", 0)))
    c2.metric("Precision", pct(test.get("precision", 0)))
    c3.metric("Recall", pct(test.get("recall", 0)))
    c4.metric("F1", pct(test.get("f1", 0)))
    c5.metric("PR-AUC", f"{test.get('pr_auc', 0):.4f}")

    with st.container(border=True):
        st.markdown('<div class="section-kicker">Test-set confusion</div>'
                    '<h3 style="margin:.1rem 0 .5rem;">One-shot evaluation</h3>', unsafe_allow_html=True)
        a, b, c = st.columns([1, 1, 1])
        with a:
            show_figure("17_final_confusion_matrix.png", "Confusion matrix at the validation-selected threshold")
        with b:
            show_figure("18_final_roc_pr.png", "ROC and precision-recall curves")
        with c:
            show_figure("19_final_calibration.png", "Calibration on the untouched test set")

    tabs = st.tabs(["Split integrity", "Threshold", "Leakage audit", "Candidate models"])
    with tabs[0]:
        split = DATA["split"]
        if split:
            rows = []
            for part in ("train", "val", "test"):
                d = split.get(part, {})
                rows.append({"partition": part, "rows": d.get("rows"),
                             "legitimate": d.get("legitimate"),
                             "phishing": d.get("phishing"),
                             "phishing_%": d.get("phishing_pct")})
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
            st.json({"index_overlap": split.get("index_overlap"),
                     "url_overlap": split.get("url_overlap"),
                     "domain_overlap": split.get("domain_overlap")})
        else:
            st.caption("Split report not generated yet.")
    with tabs[1]:
        th = DATA["threshold"]
        if not th.empty:
            fig = go.Figure()
            for col, color, name in [("precision", BLUE, "Precision"),
                                     ("recall", RED, "Recall"),
                                     ("fbeta", TEAL, "F2")]:
                fig.add_trace(go.Scatter(x=th["threshold"], y=th[col], name=name,
                                         line=dict(color=color, width=2.4)))
            thr = meta.get("threshold", 0.5)
            fig.add_vline(x=thr, line_dash="dash", line_color="#F5F5F7",
                          annotation_text=f"chosen {thr:.2f}", annotation_position="top")
            fig.update_layout(**DARK_LAYOUT, height=380,
                              xaxis=dict(title="Decision threshold", gridcolor="#23232B"),
                              yaxis=dict(title="Score", gridcolor="#23232B"),
                              legend=dict(orientation="h", y=1.1, x=0))
            st.plotly_chart(fig, config={"displayModeBar": False}, width="stretch")
            st.caption("Threshold chosen on validation by maximising F2, which weights phishing recall twice as heavily as precision.")
        else:
            st.caption("Threshold table not generated yet.")
    with tabs[2]:
        cfg = DATA["configs"]
        if not cfg.empty:
            st.dataframe(cfg[["configuration", "n_features", "val_roc_auc", "val_pr_auc",
                              "val_recall", "val_precision", "val_false_alarms_per_1000"]]
                         .sort_values("val_pr_auc", ascending=False),
                         hide_index=True, width="stretch")
            st.plotly_chart(_config_chart(cfg), config={"displayModeBar": False}, width="stretch")
            st.caption("The full 50-feature set includes page-content shortcuts. Removing the seven suspects barely changes the score, which is why the deployed model uses URL-only evidence.")
        else:
            st.caption("Feature-configuration comparison not generated yet.")
    with tabs[3]:
        cand = DATA["candidates"]
        if not cand.empty:
            st.dataframe(cand, hide_index=True, width="stretch")
            st.caption("Candidate selection used validation PR-AUC; the test set was opened only after the final model, ensemble weight and threshold were frozen.")
        else:
            st.caption("Candidate comparison not generated yet.")


# ---------------------------------------------------------------------------
# Research question notes
# ---------------------------------------------------------------------------
def render_research() -> None:
    section("Research notes", "Three questions, answered with experiments",
            "Feature minimality, URL-only vs page-content, and adversarial robustness — with honest limitations.")
    a = DATA["rq1_answer"]
    rq3 = DATA["rq3_answer"]
    test = DATA["test"]
    c1, c2, c3 = st.columns(3)
    c1.metric("RQ1 · minimal features", str(a.get("minimal_subset_size", "—")),
              f"of {a.get('all_features', 45)} URL-text features")
    c2.metric("RQ2 · URL-only test AUC", f"{test.get('roc_auc', 0):.4f}",
              "one-shot test")
    c3.metric("RQ3 · worst evasion", pct(rq3.get("worst_evasion_rate", 0)),
              rq3.get("worst_transformation", "—"))

    tabs = st.tabs(["RQ1 · minimal features", "RQ2 · URL-only vs page content", "RQ3 · robustness", "Limitations"])
    with tabs[0]:
        rq1 = DATA["rq1"]
        if not rq1.empty:
            st.plotly_chart(_rq1_chart(rq1), config={"displayModeBar": False}, width="stretch")
            st.dataframe(rq1[["n_features", "cv_roc_auc_mean", "cv_roc_auc_std",
                              "val_roc_auc", "val_recall", "val_precision", "val_f1",
                              "fit_seconds_mean"]], hide_index=True, width="stretch")
            st.markdown(f"""
**Answer.** Ten URL-text features retain virtually all of the validated performance:
ROC-AUC **{a.get('best_validation_roc_auc', 0):.4f}** and recall **{pct(a.get('best_validation_recall', 0))}**.
The top five features are `{', '.join(a.get('top_5_features', []))}`.
Dropping from 45 to 5 features costs a large amount of recall, so the practical minimum is about ten.

**Caveat.** Several of the winning features (`has_www`, `has_trailing_slash`, `path_length`) encode the
PhiUSIIL template for a "legitimate" URL (a bare HTTPS home page), not a universal law of phishing.
That is why the app shows a distribution warning on deep links and why the leakage audit exists.
""")
            st.dataframe(DATA["rq1_rank"].head(15)[["feature", "mutual_information", "chi2",
                                                    "rf_importance", "consensus_rank"]],
                         hide_index=True, width="stretch")
        else:
            st.caption("RQ1 results not generated yet.")
    with tabs[1]:
        rq2 = DATA["rq2"]
        if not rq2.empty:
            st.dataframe(rq2, hide_index=True, width="stretch")
            show_figure("rq2_roc_pr.png", "URL-only vs page-content vs full feature set")
            prod = test
            st.markdown(f"""
**Answer.** Page-content features do not buy a meaningful advantage once the seven shortcut features are removed.
The URL-only XGBoost model reaches validation PR-AUC
**{rq2[rq2['model_group'].str.startswith('A')]['pr_auc'].max():.4f}** and the page-content + URL model reaches
**{rq2[rq2['model_group'].str.startswith('B')]['pr_auc'].max():.4f}**.
The deployed URL-only model scores **{prod.get('roc_auc', 0):.4f} ROC-AUC** and
**{pct(prod.get('recall', 0))} phishing recall** on the one-shot test set.

**Caveat.** The comparison is not evidence that URL-only detection is equally good in the wild.
PhiUSIIL's legitimate URLs are unusually homogeneous, and page-content features are measured after a page visit,
which a safe detector should avoid. The URL-only result is the defensible headline; the page-content result is an
upper-bound reference, not a deployment option.
""")
        else:
            st.caption("RQ2 results not generated yet.")
    with tabs[2]:
        rq3df = DATA["rq3"]
        if not rq3df.empty:
            st.plotly_chart(_rq3_chart(rq3df), config={"displayModeBar": False}, width="stretch")
            rq3cols = ["transformation", "preserves_host",
                       "preserves_registered_domain" if "preserves_registered_domain" in rq3df.columns else "preserves_host",
                       "n_phishing", "original_phishing_recall", "modified_phishing_recall",
                       "evasion_rate", "modified_false_positive_rate"]
            st.dataframe(rq3df[[c for c in dict.fromkeys(rq3cols) if c in rq3df.columns]],
                         hide_index=True, width="stretch")
            st.markdown(f"""
**Answer.** The frozen model is not adversarially robust. The worst edit that keeps the same
registered domain is **{rq3.get('worst_transformation', '—')}** with an evasion rate of
**{pct(rq3.get('worst_evasion_rate', 0))}**. The mean evasion across registered-domain-preserving
edits is **{pct(rq3.get('mean_evasion_registered_domain', rq3.get('mean_evasion_host_preserving', 0)))}**.
Chaining a sub-domain, phishing vocabulary and query parameters evades
**{pct(rq3.get('combined_evasion_rate', 0))}** of the sampled phishing URLs. The collateral cost is
severe: the worst edit raises the false-positive rate on legitimate URLs to
**{pct(rq3.get('max_modified_false_positive_rate', 0))}** ({rq3.get('worst_fpr_transformation', '—')}).

**Caveat.** `preserves_host` means the exact host string is unchanged. `preserves_registered_domain`
also allows an added sub-domain, which may not resolve. Edits that change the registered domain are
reported separately and are not claimed to preserve the destination. The experiment measures model
behaviour on modified strings, not whether a browser would reach the same page.
""")
            show_figure("rq3_robustness.png", "RQ3: phishing recall before and after evasion transformations")
        else:
            st.caption("RQ3 results not generated yet.")
    with tabs[3]:
        st.markdown("""
<div class="pg-card">
<h3 style="margin-top:0;">What this project does <i>not</i> prove</h3>
<div class="pg-muted" style="line-height:1.7;">
<ul>
<li><b>Not a safety guarantee.</b> A low phishing probability is a model estimate, not a certificate that a website is safe.</li>
<li><b>Template sensitivity.</b> The legitimate class in PhiUSIIL is dominated by bare <span class="pg-mono">https://www.domain</span> home pages. Deep links, URL parameters and non-www hosts differ from that template and can raise the score.</li>
<li><b>Dataset age and geography.</b> The data is a 2024 research snapshot; phishing campaigns and hosting patterns change quickly.</li>
<li><b>No live threat intelligence.</b> PhishGuard never visits a URL, resolves DNS, checks certificates or queries a blocklist. It sees only characters.</li>
<li><b>Adversarial fragility.</b> Small URL edits can change the score substantially. The robustness experiment quantifies this rather than hiding it.</li>
<li><b>Not a replacement for browser protection.</b> Use it as an explainable second opinion alongside safe browsing, MFA and organisational controls.</li>
</ul>
</div>
</div>
""", unsafe_allow_html=True)
        st.markdown("""
<div class="pg-card" style="margin-top:.8rem;">
<h3 style="margin-top:0;">Safety and ethics</h3>
<div class="pg-muted" style="line-height:1.7;">
PhishGuard is deliberately offline: it never opens, resolves, scrapes or screenshots a submitted URL.
User input is escaped before display and is never rendered as an active link. Scan history lives only in the
Streamlit session and is discarded when the session ends. The dataset is public, licensed CC BY 4.0, and contains
no personal data collected by this project.
</div>
</div>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Sidebar and page assembly
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("""
<div style="padding:.2rem 0 .6rem;">
  <div style="font-family:'Bebas Neue',sans-serif;font-size:2.1rem;letter-spacing:.06em;line-height:1;">
    PHISH<span style="color:#E50914">GUARD</span>
  </div>
  <div class="pg-muted" style="margin-top:.25rem;">AI phishing URL detector</div>
</div>
""", unsafe_allow_html=True)
    test = DATA["test"]
    st.metric("Test recall", pct(test.get("recall", 0)))
    st.metric("Test ROC-AUC", f"{test.get('roc_auc', 0):.4f}")
    st.caption(f"Threshold {META.get('threshold', 0):.2f} · {META.get('n_features', 45)} URL features")
    st.markdown("---")
    st.markdown("**Safety pledge**")
    st.caption("URLs are parsed as text. No HTTP requests, DNS lookups, redirects, screenshots or page scraping.")
    if st.button("Clear session history", icon=":material/delete:", width="stretch"):
        st.session_state["history"] = []
        st.session_state.pop("last", None)
        st.toast("History cleared.")
    st.markdown("---")
    st.caption("DS-311 Data Mining · Group 4\nAyesha Alam · Sara Ilyas · Muhammad Hassaan Adil\nNUST BS Artificial Intelligence")

hero()
tabs = st.tabs(["Scanner", "Threat intelligence", "Model lab", "Research notes"])
with tabs[0]:
    render_scanner()
with tabs[1]:
    render_dashboard()
with tabs[2]:
    render_model_lab()
with tabs[3]:
    render_research()

footer()
