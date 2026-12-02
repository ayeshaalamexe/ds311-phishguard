"""Integrity tests for cleaning, deduplication and the 70/15/15 split."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from src import config as C


def test_clean_dataset_matches_documented_counts() -> None:
    if not C.CLEAN_PARQUET.exists():
        pytest.skip("Clean dataset missing; run `python run.py clean`.")
    clean = pd.read_parquet(C.CLEAN_PARQUET)
    assert len(clean) == 235_370
    assert clean["URL"].duplicated().sum() == 0
    assert clean["URL"].isna().sum() == 0
    assert clean["label"].value_counts().to_dict() == {1: 134_850, 0: 100_520}
    assert (clean["is_phishing"] == 1 - clean["label"]).all()


def test_split_sizes_and_stratification(splits) -> None:
    sizes = {name: len(df) for name, df in splits.items()}
    assert sizes == {"train": 164_759, "val": 35_305, "test": 35_306}
    assert sum(sizes.values()) == 235_370
    for name, df in splits.items():
        share = df["is_phishing"].mean()
        assert 0.425 <= share <= 0.430, f"{name} phishing share drifted: {share}"
        assert (df["is_phishing"] == 1 - df["label"]).all()


def test_split_partitions_do_not_overlap(splits) -> None:
    urls = {name: set(df["URL"]) for name, df in splits.items()}
    assert urls["train"].isdisjoint(urls["val"])
    assert urls["train"].isdisjoint(urls["test"])
    assert urls["val"].isdisjoint(urls["test"])

    if not C.SPLIT_INDICES.exists():
        pytest.skip("split_indices.csv missing.")
    idx = pd.read_csv(C.SPLIT_INDICES)
    row_ids = {name: set(idx.loc[idx["split"] == name, "row_id"]) for name in splits}
    assert row_ids["train"].isdisjoint(row_ids["val"])
    assert row_ids["train"].isdisjoint(row_ids["test"])
    assert row_ids["val"].isdisjoint(row_ids["test"])
    assert sum(len(v) for v in row_ids.values()) == 235_370


def test_split_indices_file_agrees_with_parquet(splits) -> None:
    if not C.SPLIT_INDICES.exists():
        pytest.skip("split_indices.csv missing.")
    idx = pd.read_csv(C.SPLIT_INDICES)
    assert len(idx) == 235_370
    assert set(idx["split"]) == {"train", "val", "test"}
    for name, df in splits.items():
        saved = idx.loc[idx["split"] == name, "URL"].reset_index(drop=True)
        assert saved.equals(df["URL"].reset_index(drop=True))


def test_no_duplicate_or_missing_urls_in_any_split(splits) -> None:
    for name, df in splits.items():
        assert df["URL"].duplicated().sum() == 0, name
        assert df["URL"].notna().all(), name
        assert df["is_phishing"].isin([0, 1]).all(), name


def test_report_json_is_consistent(splits) -> None:
    path = C.REPORTS / "split_report.json"
    if not path.exists():
        pytest.skip("split_report.json missing.")
    report = json.loads(path.read_text(encoding="utf-8"))
    assert report["seed"] == 42
    assert report["total"]["rows"] == 235_370
    for name in ("train", "val", "test"):
        assert report[name]["rows"] == len(splits[name])
        assert report[name]["phishing"] == int(splits[name]["is_phishing"].sum())
    assert all(v == 0 for v in report["url_overlap"].values())
    assert all(v == 0 for v in report["index_overlap"].values())


def test_url_feature_cache_covers_clean_rows() -> None:
    path = C.DATA_PROCESSED / "url_string_features.parquet"
    if not path.exists():
        pytest.skip("URL feature cache missing.")
    cache = pd.read_parquet(path)
    assert len(cache) == 235_370
    assert "URL" in cache.columns
    assert [c for c in cache.columns if c != "URL"] == C.STRING_FEATURES
    assert cache.notna().all().all()
    assert cache["URL"].is_unique


def test_target_derivation_is_documented() -> None:
    assert C.TARGET == "is_phishing"
    assert C.LEGIT_LABEL == 1
    assert C.PHISH_LABEL == 0
