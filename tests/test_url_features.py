"""Unit tests for the offline URL-string feature extractor and input validation."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from src import config as C
from src.url_features import (
    FEATURE_NAMES, FEATURE_TEXT, features_table, normalize_url, registered_domain,
    split_url, url_features, validate_url_input,
)


def test_feature_list_is_consistent() -> None:
    assert len(FEATURE_NAMES) == 45
    assert FEATURE_NAMES == C.STRING_FEATURES
    assert set(FEATURE_TEXT) == set(FEATURE_NAMES)
    assert C.STRING_FEATURES_NO_HTTPS == [f for f in FEATURE_NAMES if f != "is_https"]


def test_feature_output_is_deterministic_and_numeric() -> None:
    url = "https://www.example.com/account/login?user=42&token=abc"
    first = url_features(url)
    second = url_features(url)
    assert list(first) == FEATURE_NAMES
    assert first == second
    assert all(isinstance(v, float) and math.isfinite(v) for v in first.values())


def test_basic_url_semantics() -> None:
    f = url_features("https://www.example.com/account/login?user=42")
    assert f["is_https"] == 1
    assert f["has_www"] == 1
    assert f["has_query"] == 1
    assert f["has_path"] == 1
    assert f["path_depth"] == 2
    assert f["query_params"] == 1
    assert f["domain_length"] == len("www.example.com")
    assert 0 <= f["letter_ratio"] <= 1
    assert 0 <= f["special_ratio"] <= 1
    assert f["entropy"] > 0


def test_http_and_ip_flags() -> None:
    f = url_features("http://192.168.4.21/account/login")
    assert f["is_https"] == 0
    assert f["is_ip"] == 1
    assert f["has_www"] == 0
    assert f["num_subdomains"] == 0


def test_trailing_slash_and_digits() -> None:
    f = url_features("https://example.com/2026/12/")
    assert f["has_trailing_slash"] == 1
    assert f["longest_digit_run"] == 4
    assert f["num_digits"] >= 6
    assert f["path_depth"] == 2


def test_shortener_brand_and_punycode() -> None:
    assert url_features("https://bit.ly/abc")["is_shortener"] == 1
    assert url_features("https://paypal.com.verify-account.tk/login")[
        "brand_in_subdomain_or_path"] == 1
    assert url_features("https://xn--pple-43d.com")["has_punycode"] == 1


def test_registered_domain_handles_multi_label_suffixes() -> None:
    assert registered_domain("news.bbc.co.uk") == "bbc.co.uk"
    assert registered_domain("www.example.com") == "example.com"
    assert registered_domain("192.168.4.21") == "192.168.4.21"


def test_split_url_never_raises_on_malformed_input() -> None:
    for raw in ["", "http://", "https://[::1", "http://exa mple.com", "::::"]:
        parts = split_url(raw)
        assert set(parts) == {"scheme", "host", "port", "path", "query",
                              "fragment", "userinfo"}


def test_batch_features_matches_single_rows() -> None:
    urls = ["https://example.com", "http://bit.ly/x?q=1", "https://a.b.co.uk/path"]
    table = features_table(urls)
    assert list(table.columns) == FEATURE_NAMES
    assert len(table) == len(urls)
    for i, url in enumerate(urls):
        expected = url_features(url)
        assert table.iloc[i].to_dict() == pytest.approx(expected)


def test_normalisation_assumes_https() -> None:
    url, assumed = normalize_url("  example.com/login  ")
    assert url == "https://example.com/login"
    assert assumed is True
    url, assumed = normalize_url("http://example.com")
    assert url == "http://example.com"
    assert assumed is False


@pytest.mark.parametrize("raw", [
    "",
    "   ",
    "javascript:alert(1)",
    "data:text/html,<script>alert(1)</script>",
    "file:///etc/passwd",
    "ftp://example.com/file",
    "http:///path-only",
    "https://exa mple.com",
    "http://a..b.com",
    "x" * 5000,
])
def test_validation_rejects_unsafe_or_invalid_input(raw: str) -> None:
    ok, _, reason = validate_url_input(raw)
    assert ok is False
    assert reason


@pytest.mark.parametrize("raw,expected_https", [
    ("https://www.example.com", True),
    ("http://example.com", False),
    ("example.com", True),
    ("192.168.4.21/login", True),
    ("[2001:db8::1]/path", True),
])
def test_validation_accepts_http_urls(raw: str, expected_https: bool) -> None:
    ok, normalised, _ = validate_url_input(raw)
    assert ok is True
    assert normalised.startswith("https://") is expected_https
    assert split_url(normalised)["host"]


def test_control_characters_are_rejected() -> None:
    ok, _, reason = validate_url_input("https://example.com/\x00evil")
    assert not ok
    assert "control" in reason.lower()
