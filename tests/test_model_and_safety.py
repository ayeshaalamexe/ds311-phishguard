"""Tests for the saved model, inference and the safety-critical HTML rendering."""
from __future__ import annotations

import html

import numpy as np
import pytest

from src import config as C
from src.inference import Prediction, risk_band
from src.url_features import FEATURE_NAMES


def test_saved_bundle_contract(predictor) -> None:
    assert predictor.threshold == pytest.approx(float(predictor.bundle["threshold"]))
    assert 0.0 < predictor.threshold < 1.0
    assert predictor.features == FEATURE_NAMES
    assert len(predictor.models) >= 1
    for entry in predictor.models:
        assert entry["type"] in {"xgb", "sklearn_features", "tfidf", "tfidf_svc"}
        assert float(entry.get("weight", 1.0)) > 0


def test_threshold_metadata_is_present() -> None:
    if not C.THRESHOLD_JSON.exists():
        pytest.skip("threshold.json missing.")
    import json

    d = json.loads(C.THRESHOLD_JSON.read_text(encoding="utf-8"))
    assert 0.05 <= d["threshold"] <= 0.95
    assert "F2" in d["policy"]


@pytest.mark.parametrize("url", [
    "https://www.google.com",
    "https://github.com/openai/openai-python",
    "http://www.paypal.com.verify-account.secure-login.tk/session",
    "http://192.168.4.21/account/login/verify?session=8f3a2c",
])
def test_predictor_returns_valid_probabilities(predictor, url: str) -> None:
    pred = predictor.predict(url)
    assert isinstance(pred, Prediction)
    assert 0.0 <= pred.probability <= 1.0
    assert pred.classification in {"phishing", "legitimate"}
    assert (pred.classification == "phishing") == (pred.probability >= predictor.threshold)
    assert pred.risk_level in {"CRITICAL", "HIGH", "ELEVATED", "LOW", "MINIMAL"}
    assert 0.5 <= pred.confidence <= 1.0
    assert pred.reasons and pred.template_notes is not None


def test_predictor_is_deterministic(predictor) -> None:
    url = "https://example.com/a/b?q=1"
    a = predictor.predict(url).probability
    b = predictor.predict(url).probability
    assert a == pytest.approx(b, abs=1e-12)


def test_batch_scoring_is_consistent_with_single(predictor) -> None:
    urls = ["https://www.google.com", "http://bit.ly/x"]
    batch = predictor.predict_proba(urls)
    singles = [predictor.predict(u).probability for u in urls]
    assert np.allclose(batch, singles, atol=1e-12)


def test_predictor_rejects_invalid_input(predictor) -> None:
    with pytest.raises(ValueError):
        predictor.predict("javascript:alert(1)")
    with pytest.raises(ValueError):
        predictor.predict("")


def test_feature_explanations_are_consistent(predictor) -> None:
    url = "http://secure-login.verify-account.tk/session?id=42"
    df = predictor.explain_features(url, top_n=8)
    assert len(df) == 8
    assert set(df.columns) >= {
        "feature", "meaning", "value", "contribution_log_odds",
        "effect_on_probability", "direction",
    }
    assert df["feature"].isin(FEATURE_NAMES).all()
    assert df["contribution_log_odds"].abs().is_monotonic_decreasing


def test_text_explanations_escape_untrusted_tokens(predictor) -> None:
    pieces = predictor.explain_text("https://example.com/<script>alert(1)</script>")
    assert isinstance(pieces, list)
    from app.explanations import text_pieces_html

    rendered = text_pieces_html([("<script>alert(1)</script>", 0.3)])
    assert "<script>" not in rendered
    assert "&lt;script&gt;" in rendered


def test_result_html_escapes_the_url() -> None:
    from app.explanations import result_html

    pred = Prediction(
        url='https://example.com/<img src=x onerror=alert(1)>',
        probability=0.91,
        threshold=0.4,
        classification="phishing",
        risk_level="CRITICAL",
        risk_label="Very high risk",
        confidence=0.91,
        reasons=["A <b>bold</b> reason"],
        template_notes=[],
    )
    rendered = result_html(pred)
    assert "<img src=x" not in rendered
    assert "&lt;img" in rendered
    assert "<b>bold</b>" not in rendered
    assert "&lt;b&gt;bold&lt;/b&gt;" in rendered


def test_history_html_escapes_urls() -> None:
    from app.explanations import history_html

    rendered = history_html([{
        "url": '"><script>alert(1)</script>',
        "verdict": "PHISHING",
        "classification": "phishing",
        "probability": 0.99,
        "risk": "CRITICAL",
        "at": "12:00:00",
    }])
    assert "<script>" not in rendered
    assert "&lt;script&gt;" in rendered


def test_escaping_helper_handles_quotes() -> None:
    from app.utils import esc

    assert esc('" onmouseover="alert(1)') == "&quot; onmouseover=&quot;alert(1)"


def test_risk_bands_are_ordered() -> None:
    assert risk_band(0.99, 0.09)[0] == "CRITICAL"
    assert risk_band(0.70, 0.09)[0] == "HIGH"
    assert risk_band(0.50, 0.09)[0] == "ELEVATED"
    assert risk_band(0.20, 0.09)[0] == "ELEVATED"
    assert risk_band(0.05, 0.09)[0] == "LOW"
    assert risk_band(0.01, 0.09)[0] == "MINIMAL"
    assert risk_band(0.70, 0.50)[0] == "HIGH"
    assert risk_band(0.40, 0.50)[0] == "LOW"


def test_model_metadata_matches_bundle(predictor) -> None:
    if not C.MODEL_METADATA.exists():
        pytest.skip("model_metadata.json missing.")
    import json

    meta = json.loads(C.MODEL_METADATA.read_text(encoding="utf-8"))
    assert meta["n_features"] == len(FEATURE_NAMES)
    assert meta["threshold"] == pytest.approx(predictor.threshold)
    assert meta["data"]["clean_rows"] == 235_370
    assert meta["data"]["train_rows"] + meta["data"]["val_rows"] + meta["data"]["test_rows"] == 235_370
