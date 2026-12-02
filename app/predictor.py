"""App-facing inference wrapper (keeps the root of the repo on sys.path)."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.inference import (  # noqa: E402,F401
    PhishGuardPredictor, Prediction, load_metadata, load_predictor, risk_band,
    template_notes,
)
