"""Shared fixtures for the PhishGuard test-suite."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


@pytest.fixture(scope="session")
def root() -> Path:
    return ROOT


@pytest.fixture(scope="session")
def splits():
    import pandas as pd

    from src import config as C

    paths = {"train": C.TRAIN_PARQUET, "val": C.VAL_PARQUET, "test": C.TEST_PARQUET}
    if not all(p.exists() for p in paths.values()):
        pytest.skip("Processed splits are not available; run `python run.py split`.")
    return {name: pd.read_parquet(path) for name, path in paths.items()}


@pytest.fixture(scope="session")
def predictor():
    from src.inference import load_predictor

    from src import config as C

    if not C.FINAL_MODEL.exists():
        pytest.skip("Final model is not available; run `python run.py finalize`.")
    return load_predictor()
