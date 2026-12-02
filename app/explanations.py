"""Presentation helpers for predictions, explanations and history."""
from __future__ import annotations

import html

import pandas as pd
import plotly.graph_objects as go

from .utils import esc

RED = "#E50914"
RED_LIGHT = "#FF4D57"
TEAL = "#2BD9A4"
BLUE = "#5B8DEF"
AMBER = "#FFB020"
MUTED = "#9A9AA8"


def _ring_color(pred) -> str:
    if pred.risk_level in ("CRITICAL", "HIGH"):
        return RED
    if pred.risk_level == "ELEVATED":
        return AMBER
    return TEAL


def result_html(pred) -> str:
    p = pred.probability
    safe = pred.classification == "legitimate"
    verdict = "NO PHISHING SIGNALS DETECTED" if safe else "HIGH PHISHING RISK"
    card_class = "result-card safe" if safe else "result-card"
    verdict_class = "green" if safe else "red"
    ring = _ring_color(pred)
    phish_pct = 100 * p
    legit_pct = 100 * (1 - p)
    conf_pct = 100 * pred.confidence
    risk_label = pred.risk_label
    advice = (
        "Treat this as a weak signal, not a safety guarantee. Verify the domain independently, "
        "especially before entering a password, card number or one-time code."
        if safe else
        "Do not enter credentials, card details or one-time codes. Close the page and reach the "
        "organisation through its official website or app that you open yourself."
    )
    advice_class = "advice safe" if safe else "advice"
    reason_class = "reason safe" if safe else "reason"
    reasons = "".join(
        f'<div class="{reason_class}"><span class="dot">{"✓" if safe else "!"}</span><span>{esc(r)}</span></div>'
        for r in pred.reasons
    )
    return f"""
<div class="result-wrap">
  <div class="{card_class}">
    <div class="result-head">
      <div class="risk-ring" style="--p:{phish_pct:.1f}; --ring:{ring};">
        <div class="ring-inner"><b>{phish_pct:.0f}</b><small>RISK / 100</small></div>
      </div>
      <div style="flex:1; min-width:260px;">
        <div class="section-kicker">PhishGuard verdict</div>
        <div class="verdict {verdict_class}">{verdict}</div>
        <div class="result-url">{esc(pred.url)}</div>
        <div class="result-meta">
          <span class="meta-pill {('green' if safe else 'red')}">{esc(risk_label)}</span>
          <span class="meta-pill">Threshold {pred.threshold:.2f}</span>
          <span class="meta-pill">Confidence {conf_pct:.0f}%</span>
          <span class="meta-pill">URL text only</span>
        </div>
      </div>
    </div>
    <div class="prob-row">
      <div class="prob-label"><span>Phishing probability</span><b>{phish_pct:.1f}%</b></div>
      <div class="prob-track"><div class="prob-fill red" style="width:{phish_pct:.1f}%"></div></div>
    </div>
    <div class="prob-row">
      <div class="prob-label"><span>Legitimate probability</span><b>{legit_pct:.1f}%</b></div>
      <div class="prob-track"><div class="prob-fill green" style="width:{legit_pct:.1f}%"></div></div>
    </div>
    <div style="margin-top:1.2rem;">
      <div class="section-kicker">Why</div>
      {reasons}
    </div>
    <div style="margin-top:1rem;" class="{advice_class}">{esc(advice)}</div>
    {('<div class="advice" style="margin-top:.7rem;"><b>Template mismatch.</b> This URL does not look like the benchmark\'s legitimate class (mostly bare HTTPS home pages), so a high score can be a false positive. Verify the registered domain independently before acting on the verdict.</div>' if pred.template_notes else '')}
    <div class="pg-muted" style="margin-top:.8rem;">
      The phishing probability is the model's raw output. Confidence = max(probability, 1 - probability)
      and is <b>not</b> a calibrated guarantee. A score below the threshold is not proof that a site is safe.
    </div>
  </div>
</div>
"""


def explanation_figure(df: pd.DataFrame, title: str = "What moved the score") -> go.Figure:
    d = df.copy()
    d["effect_pct"] = d["effect_on_probability"] * 100
    d = d.sort_values("effect_pct", key=lambda s: s.abs(), ascending=True)
    colors = [RED if v >= 0 else BLUE for v in d["effect_pct"]]
    custom = list(zip(d["value"].round(3), d["contribution_log_odds"].round(3)))
    fig = go.Figure(go.Bar(
        x=d["effect_pct"], y=d["meaning"], orientation="h",
        marker_color=colors, marker_line_width=0,
        customdata=custom,
        hovertemplate="<b>%{y}</b><br>Value: %{customdata[0]}<br>"
                      "Change: %{x:.2f} pp<br>Log-odds: %{customdata[1]:.3f}<extra></extra>",
    ))
    fig.add_vline(x=0, line_color="#4B4B57", line_width=1)
    fig.update_layout(
        template="plotly_dark",
        title=dict(text=title, font=dict(size=15, color="#F5F5F7")),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=max(300, 40 + 34 * len(d)),
        margin=dict(l=10, r=18, t=40, b=36),
        xaxis=dict(title="Change in phishing probability (percentage points)",
                   gridcolor="#23232B", zeroline=False),
        yaxis=dict(title="", tickfont=dict(size=10)),
        font=dict(family="Inter, sans-serif", color="#D6D6E0"),
        showlegend=False,
    )
    return fig


def signal_cards(df: pd.DataFrame, top_n: int = 4) -> str:
    up = df[df["effect_on_probability"] > 0].head(top_n)
    down = df[df["effect_on_probability"] < 0].sort_values("effect_on_probability").head(top_n)
    def block(rows, cls, label, arrow):
        if rows.empty:
            return f'<div class="pg-muted">{label}: none stood out.</div>'
        items = "".join(
            f'<div class="reason {cls}"><span class="dot">{arrow}</span>'
            f'<span><b>{esc(r.meaning)}</b> = {esc(round(float(r.value), 3))} '
            f'<span class="pg-muted">({r.effect_on_probability*100:+.1f} pp)</span></span></div>'
            for r in rows.itertuples()
        )
        return f'<div class="section-kicker">{label}</div>{items}'
    return (block(up, "", "Increases phishing risk", "↑") +
            '<div style="height:.6rem"></div>' +
            block(down, "safe", "Reduces phishing risk", "↓"))


def text_pieces_html(pieces: list[tuple[str, float]]) -> str:
    if not pieces:
        return '<div class="pg-muted">No character n-grams pushed toward phishing in this URL.</div>'
    chips = "".join(
        f'<span class="meta-pill red pg-mono">{esc(token)} <span style="opacity:.7">+{value:.2f}</span></span>'
        for token, value in pieces
    )
    return f'<div class="result-meta">{chips}</div>'


def history_html(history: list[dict]) -> str:
    if not history:
        return '<div class="pg-muted">No scans in this session yet.</div>'
    rows = []
    for item in history[:12]:
        cls = "green" if item["classification"] == "legitimate" else "red"
        rows.append(
            f'<div class="history-item">'
            f'<div class="u">{esc(item["url"])}</div>'
            f'<div style="display:flex;justify-content:space-between;gap:.5rem;margin-top:.2rem;">'
            f'<span class="s" style="color:{"#5CF0C5" if cls=="green" else "#FF4D57"}">'
            f'{esc(item["verdict"])}</span>'
            f'<span class="pg-muted">{item["probability"]*100:.1f}% · {esc(item["risk"])}</span>'
            f'</div></div>'
        )
    return "".join(rows)
