"""Canonical inference and explanation layer used by the app and experiments.

The predictor never performs network I/O.  URLs are parsed as strings only.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

import joblib
import numpy as np
import pandas as pd

from . import config as C
from .url_features import (
    FEATURE_NAMES, FEATURE_TEXT, SUSPICIOUS_WORDS, features_table, split_url,
    validate_url_input,
)

try:
    import xgboost as xgb
except Exception:  # pragma: no cover
    xgb = None

def risk_band(probability: float, threshold: float = 0.5) -> tuple[str, str]:
    """Map a probability to a risk band that is anchored to the operating threshold.

    Bands are intentionally monotonic in probability: anything at or above the
    threshold is at least ELEVATED, and only high absolute probabilities are HIGH
    or CRITICAL.
    """
    p = float(probability)
    if p >= max(0.85, threshold):
        return "CRITICAL", "Very high risk"
    if p >= max(0.65, threshold):
        return "HIGH", "High risk"
    if p >= threshold:
        return "ELEVATED", "Elevated risk"
    if p >= 0.45 * threshold:
        return "LOW", "Low risk"
    return "MINIMAL", "Minimal signals"


@dataclass
class Prediction:
    url: str
    probability: float
    threshold: float
    classification: str          # "phishing" or "legitimate"
    risk_level: str
    risk_label: str
    confidence: float            # max(p, 1-p), a model confidence, not calibrated certainty
    reasons: list[str]
    template_notes: list[str]


class PhishGuardPredictor:
    def __init__(self, bundle: dict[str, Any]):
        self.bundle = bundle
        self.models = bundle.get("models", [])
        self.features = bundle.get("features", FEATURE_NAMES)
        self.threshold = float(bundle.get("threshold", 0.5))
        self.baseline = bundle.get("baseline") or {}
        self.metadata = bundle.get("metadata", {})

    # ------------------------------------------------------------------
    # Scoring
    # ------------------------------------------------------------------
    def _model_scores(self, urls: list[str]) -> list[tuple[str, np.ndarray]]:
        feats = None
        out = []
        for entry in self.models:
            kind = entry["type"]
            model = entry["model"]
            if kind in ("xgb", "sklearn_features"):
                if feats is None:
                    feats = features_table(urls)[self.features]
                if kind == "xgb":
                    score = model.predict_proba(feats)[:, 1]
                else:
                    score = model.predict_proba(feats)[:, 1]
            elif kind == "tfidf":
                score = model.predict_proba(urls)[:, 1]
            elif kind == "tfidf_svc":
                raw = model.decision_function(urls)
                score = 1.0 / (1.0 + np.exp(-np.asarray(raw)))
            else:
                raise ValueError(f"Unknown model type: {kind}")
            out.append((entry.get("name", kind), np.asarray(score, dtype=float)))
        return out

    def predict_proba(self, urls: list[str]) -> np.ndarray:
        scores = self._model_scores(urls)
        if not scores:
            raise RuntimeError("The model bundle contains no models.")
        weights = [float(e.get("weight", 1.0)) for e in self.models]
        total = sum(weights) if sum(weights) else 1.0
        stacked = np.vstack([s for _, s in scores])
        w = np.asarray(weights) / total
        return np.clip((stacked * w[:, None]).sum(axis=0), 0.0, 1.0)

    # ------------------------------------------------------------------
    # User-facing prediction
    # ------------------------------------------------------------------
    def predict(self, raw_url: str) -> Prediction:
        ok, url, message = validate_url_input(raw_url)
        if not ok:
            raise ValueError(message)
        p = float(self.predict_proba([url])[0])
        classification = "phishing" if p >= self.threshold else "legitimate"
        level, label = risk_band(p, self.threshold)
        confidence = max(p, 1 - p)
        reasons = self._reasons(url, p)
        notes = template_notes(url)
        return Prediction(url=url, probability=p, threshold=self.threshold,
                          classification=classification, risk_level=level,
                          risk_label=label, confidence=confidence,
                          reasons=reasons, template_notes=notes)

    def _reasons(self, url: str, p: float) -> list[str]:
        f = features_table([url]).iloc[0].to_dict()
        reasons = []
        if not f["is_https"]:
            reasons.append("The URL does not use HTTPS; every legitimate URL in the training data did.")
        if not f["has_www"]:
            reasons.append("The host does not start with 'www.', unlike the legitimate examples the model was trained on.")
        if f["has_path"]:
            reasons.append(f"The URL has a path with {int(f['path_depth'])} segment(s); the training-data legitimate URLs are mostly bare home pages.")
        if f["num_suspicious_words"] >= 2:
            reasons.append(f"It contains {int(f['num_suspicious_words'])} suspicious words such as login, verify or account.")
        if f["num_digits"] >= 4:
            reasons.append(f"It contains {int(f['num_digits'])} digits, which is uncommon for the legitimate examples.")
        if f["num_subdomains"] >= 2:
            reasons.append(f"The host has {int(f['num_subdomains'])} sub-domain label(s), a common impersonation pattern.")
        if f["is_ip"]:
            reasons.append("The host is a raw IP address rather than a domain name.")
        if f["has_obfuscation"]:
            reasons.append("The URL contains percent-encoded characters, which can hide the real path.")
        if f["is_shortener"]:
            reasons.append("The host is a known link shortener, which hides the final destination.")
        if f["brand_in_subdomain_or_path"]:
            reasons.append("A well-known brand name appears outside the registered domain.")
        if not reasons:
            reasons.append("No single strong warning sign stood out; the score combines many weak URL-shape signals.")
        if p >= self.threshold:
            reasons.append("Overall, the combination of these signals pushed the model above its phishing threshold.")
        else:
            reasons.append("Overall, the combination stayed below the phishing threshold, but this is not proof of safety.")
        return reasons

    # ------------------------------------------------------------------
    # Explanations
    # ------------------------------------------------------------------
    def explain_features(self, url: str, top_n: int = 8) -> pd.DataFrame:
        """Per-feature contributions, positive = toward phishing."""
        feats = features_table([url])[self.features]
        xgb_entry = next((m for m in self.models if m["type"] == "xgb"), None)
        if xgb_entry is not None and xgb is not None:
            return self._tree_shap(xgb_entry["model"], feats, top_n)
        # Fallback: sampled Shapley from a typical legitimate URL.
        return self._sampled_shapley(url, top_n)

    def _tree_shap(self, model, feats: pd.DataFrame, top_n: int) -> pd.DataFrame:
        booster = model.get_booster()
        dmat = xgb.DMatrix(feats, feature_names=self.features)
        contribs = booster.predict(dmat, pred_contribs=True)[0]
        base_margin = float(contribs[-1])
        values = contribs[:-1]
        margin = base_margin + float(values.sum())
        p = 1 / (1 + np.exp(-margin))
        p_without = 1 / (1 + np.exp(-(margin - values)))
        effect = p - p_without
        out = pd.DataFrame({
            "feature": self.features,
            "meaning": [FEATURE_TEXT.get(f, f) for f in self.features],
            "value": [float(feats.iloc[0][f]) for f in self.features],
            "contribution_log_odds": values,
            "effect_on_probability": effect,
        })
        out["direction"] = np.where(out["contribution_log_odds"] > 0, "increases risk", "reduces risk")
        out = out.reindex(out["contribution_log_odds"].abs().sort_values(ascending=False).index)
        return out.head(top_n).reset_index(drop=True)

    def _sampled_shapley(self, url: str, top_n: int, n_perm: int = 24) -> pd.DataFrame:
        entry = next((m for m in self.models if m["type"] in ("xgb", "sklearn_features")), None)
        if entry is None:
            return pd.DataFrame(columns=["feature", "meaning", "value",
                                         "contribution_log_odds", "effect_on_probability", "direction"])
        model = entry["model"]
        x = features_table([url])[self.features].iloc[0].to_numpy(dtype=float)
        x0 = np.array([float(self.baseline.get(f, 0.0)) for f in self.features])
        rng = np.random.default_rng(C.SEED)
        rows, orders = [], []
        for _ in range(n_perm):
            order = rng.permutation(len(self.features))
            cur = x0.copy()
            rows.append(cur.copy())
            for j in order:
                cur[j] = x[j]
                rows.append(cur.copy())
            orders.append(order)
        probs = model.predict_proba(pd.DataFrame(rows, columns=self.features))[:, 1]
        logits = np.log(np.clip(probs, 1e-9, 1 - 1e-9) / np.clip(1 - probs, 1e-9, 1))
        margin = logits.reshape(n_perm, len(self.features) + 1)
        effect = np.zeros(len(self.features))
        for k, order in enumerate(orders):
            effect[order] += np.diff(margin[k])
        effect /= n_perm
        base = logits.reshape(n_perm, len(self.features) + 1)[:, 0].mean()
        p = 1 / (1 + np.exp(-(base + effect.sum())))
        p_without = 1 / (1 + np.exp(-(base + effect.sum() - effect)))
        out = pd.DataFrame({
            "feature": self.features,
            "meaning": [FEATURE_TEXT.get(f, f) for f in self.features],
            "value": x,
            "contribution_log_odds": effect,
            "effect_on_probability": p - p_without,
        })
        out["direction"] = np.where(out["contribution_log_odds"] > 0, "increases risk", "reduces risk")
        out = out.reindex(out["contribution_log_odds"].abs().sort_values(ascending=False).index)
        return out.head(top_n).reset_index(drop=True)

    def explain_text(self, url: str, top_n: int = 6) -> list[tuple[str, float]]:
        entry = next((m for m in self.models if m["type"] == "tfidf"), None)
        if entry is None:
            return []
        pipe = entry["model"]
        vec = pipe.named_steps["tfidf"]
        clf = pipe.named_steps["clf"]
        x = vec.transform([url]).tocoo()
        names = vec.get_feature_names_out()
        coef = clf.coef_[0]
        contrib = x.data * coef[x.col]
        order = np.argsort(-contrib)
        out = []
        for i in order:
            if contrib[i] <= 0:
                break
            token = names[x.col[i]].replace(" ", "␠")
            out.append((token, float(contrib[i])))
            if len(out) >= top_n:
                break
        return out

    def feature_table(self, url: str) -> pd.DataFrame:
        f = features_table([url]).iloc[0]
        return pd.DataFrame({
            "feature": list(f.index),
            "meaning": [FEATURE_TEXT.get(k, k) for k in f.index],
            "value": [float(v) for v in f.values],
        })





def template_notes(url: str) -> list[str]:
    """Warn when a URL does not resemble the training-data legitimate template."""
    p = split_url(url)
    notes = []
    if p["scheme"] != "https":
        notes.append("It does not use https. Every legitimate URL in the training data used https.")
    if not p["host"].startswith("www."):
        notes.append("It does not start with www. Every legitimate URL in the training data did.")
    if p["path"].strip("/") or p["query"]:
        notes.append("It has a path or query after the domain. Training-data legitimate URLs were mostly bare home pages, "
                     "so ordinary deep links can look unusual to the model.")
    elif p["path"] == "/":
        notes.append("It ends with '/', a shape absent from the legitimate training examples.")
    return notes


def load_predictor(model_path=C.FINAL_MODEL) -> PhishGuardPredictor:
    if not model_path.exists():
        raise FileNotFoundError(
            f"Model bundle not found at {model_path}. Run `python run.py finalize` first.")
    bundle = joblib.load(model_path)
    return PhishGuardPredictor(bundle)


def load_metadata() -> dict:
    if C.MODEL_METADATA.exists():
        return json.loads(C.MODEL_METADATA.read_text(encoding="utf-8"))
    return {}
