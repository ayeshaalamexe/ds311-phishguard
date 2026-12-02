"""App-facing URL feature wrapper."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.url_features import (  # noqa: E402,F401
    FEATURE_NAMES, FEATURE_TEXT, features_table, normalize_url, split_url,
    url_features, validate_url_input,
)
