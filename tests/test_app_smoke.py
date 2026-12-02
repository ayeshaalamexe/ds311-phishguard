"""End-to-end smoke test of the Streamlit application (requires the final model)."""
from __future__ import annotations

import re
from pathlib import Path

import pytest

from src import config as C


def test_app_has_no_network_imports() -> None:
    """The scanner must analyse strings only; network clients have no place here."""
    app_files = list((C.ROOT / "app").glob("*.py"))
    assert app_files
    banned = re.compile(
        r"^\s*(?:import|from)\s+(requests|httpx|aiohttp|urllib\.request|urllib3|"
        r"socket|http\.client|ftplib|smtplib)\b",
        re.MULTILINE,
    )
    for path in app_files:
        text = path.read_text(encoding="utf-8")
        assert not banned.search(text), f"network import found in {path}"


def test_app_never_renders_active_links() -> None:
    for path in (C.ROOT / "app").glob("*.py"):
        text = path.read_text(encoding="utf-8")
        assert "<a href=" not in text.lower(), f"active link in {path}"


def test_app_default_page_renders(predictor) -> None:
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(C.ROOT / "app" / "streamlit_app.py"),
                           default_timeout=120).run()
    assert not at.exception, at.exception
    assert at.title or at.markdown, "The page rendered no content"
    text = " ".join(m.value for m in at.markdown).lower()
    assert "phishguard" in text


def test_app_can_scan_an_example(predictor) -> None:
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(C.ROOT / "app" / "streamlit_app.py"),
                           default_timeout=120).run()
    assert not at.exception, at.exception
    at.text_input[0].set_value("https://www.google.com")
    at.button[0].click().run()
    assert not at.exception, at.exception
    text = " ".join(m.value for m in at.markdown)
    assert "PhishGuard verdict" in text
    assert "https://www.google.com" in text


def test_app_example_button_scans_without_state_error(predictor) -> None:
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(C.ROOT / "app" / "streamlit_app.py"),
                           default_timeout=120).run()
    assert not at.exception, at.exception
    example = next(b for b in at.button if b.label == "Lookalike login")
    example.click().run()
    assert not at.exception, at.exception
    text = " ".join(m.value for m in at.markdown)
    assert "PhishGuard verdict" in text
    assert at.session_state["url_text"] == (
        "http://www.paypal.com.verify-account.secure-login.tk/session"
    )


def test_app_rejects_unsafe_input_without_crashing(predictor) -> None:
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(C.ROOT / "app" / "streamlit_app.py"),
                           default_timeout=120).run()
    at.text_input[0].set_value("javascript:alert(1)")
    at.button[0].click().run()
    assert not at.exception, at.exception
    errors = " ".join(e.value for e in at.error)
    assert errors
    assert "scheme" in errors.lower()
