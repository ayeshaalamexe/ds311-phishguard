"""Feature extraction cache and reproducible data splits.

The split is created **before** any model or preprocessing is fitted.  The same
row indices are saved to disk and reused by every experiment.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit, train_test_split

from . import config as C
from .url_features import FEATURE_NAMES, batch_features


def _full_feature_cache() -> pd.DataFrame | None:
    """Return the URL-keyed cache for the full cleaned dataset, if usable."""
    path = C.STRING_FEATURES_PARQUET
    if not path.exists():
        return None
    try:
        cache = pd.read_parquet(path)
    except Exception:
        return None
    if "URL" not in cache.columns:
        return None
    if len(cache) != 235_370:
        return None
    return cache


def add_string_features(df: pd.DataFrame, force: bool = False) -> pd.DataFrame:
    """Attach the 45 offline URL-text features.

    The on-disk cache is keyed by the raw URL and always represents the full
    cleaned dataset.  Splits are joined to that cache, so processing a split can
    never overwrite the cache with a smaller partition.
    """
    if not force and all(col in df.columns for col in FEATURE_NAMES):
        return df

    cache = None if force else _full_feature_cache()
    if cache is not None:
        wanted = df[["URL"]].merge(
            cache[["URL"] + FEATURE_NAMES], on="URL", how="left", validate="many_to_one",
        )
        if wanted[FEATURE_NAMES].notna().all().all():
            out = df.copy()
            for col in FEATURE_NAMES:
                out[col] = wanted[col].to_numpy()
            return out

    print(f"Extracting URL-string features for {len(df):,} URLs ...", flush=True)
    feats = batch_features(df["URL"].tolist(), show_progress=True)
    # Only the complete cleaned dataset becomes the shared cache.
    if len(df) == 235_370:
        cache_out = feats.copy()
        cache_out.insert(0, "URL", df["URL"].to_numpy())
        cache_out.to_parquet(C.STRING_FEATURES_PARQUET, index=False, compression="zstd")
    out = df.copy()
    for col in FEATURE_NAMES:
        out[col] = feats[col].to_numpy()
    return out


def _counts(df: pd.DataFrame) -> dict:
    legit = int((df[C.TARGET] == 0).sum())
    phish = int((df[C.TARGET] == 1).sum())
    total = len(df)
    return {
        "rows": int(total),
        "legitimate": legit,
        "phishing": phish,
        "legitimate_pct": round(100 * legit / max(total, 1), 4),
        "phishing_pct": round(100 * phish / max(total, 1), 4),
    }


def make_splits(df: pd.DataFrame, force: bool = False) -> dict:
    """Stratified 70/15/15 split with saved indices and integrity checks."""
    if all(p.exists() for p in (C.TRAIN_PARQUET, C.VAL_PARQUET, C.TEST_PARQUET,
                                C.SPLIT_INDICES)) and not force:
        return json.loads((C.REPORTS / "split_report.json").read_text(encoding="utf-8"))

    idx = np.arange(len(df))
    y = df[C.TARGET].to_numpy()
    train_idx, temp_idx = train_test_split(
        idx, test_size=(C.VAL_FRAC + C.TEST_FRAC), random_state=C.SEED, stratify=y
    )
    val_idx, test_idx = train_test_split(
        temp_idx, test_size=0.5, random_state=C.SEED, stratify=y[temp_idx]
    )
    for name, arr in (("train", train_idx), ("val", val_idx), ("test", test_idx)):
        arr.sort()

    split_indices = pd.DataFrame({"row_id": idx, "split": "unused"})
    split_indices.loc[train_idx, "split"] = "train"
    split_indices.loc[val_idx, "split"] = "val"
    split_indices.loc[test_idx, "split"] = "test"
    split_indices = split_indices.merge(
        df[["URL", "Domain", "registered_domain", "label", C.TARGET]],
        left_on="row_id", right_index=True, how="left",
    )
    split_indices.to_csv(C.SPLIT_INDICES, index=False)

    parts = {"train": train_idx, "val": val_idx, "test": test_idx}
    for name, arr in parts.items():
        df.iloc[arr].to_parquet(C.DATA_SPLITS / f"{name}.parquet", index=False,
                                compression="zstd")

    # Integrity checks
    overlap = {
        "train_val": int(len(np.intersect1d(train_idx, val_idx))),
        "train_test": int(len(np.intersect1d(train_idx, test_idx))),
        "val_test": int(len(np.intersect1d(val_idx, test_idx))),
    }
    url_sets = {k: set(df.iloc[v]["URL"]) for k, v in parts.items()}
    url_overlap = {
        "train_val": len(url_sets["train"] & url_sets["val"]),
        "train_test": len(url_sets["train"] & url_sets["test"]),
        "val_test": len(url_sets["val"] & url_sets["test"]),
    }
    dom_sets = {k: set(df.iloc[v]["registered_domain"]) for k, v in parts.items()}
    domain_overlap = {
        "test_domains": len(dom_sets["test"]),
        "test_domains_seen_in_train": len(dom_sets["test"] & dom_sets["train"]),
        "test_pct_seen_domains": round(100 * len(dom_sets["test"] & dom_sets["train"])
                                       / max(len(dom_sets["test"]), 1), 3),
        "test_rows_whose_domain_seen_in_train": int(
            df.iloc[test_idx]["registered_domain"].isin(dom_sets["train"]).sum()
        ),
    }
    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "seed": C.SEED,
        "method": "stratified 70/15/15 via two sklearn train_test_split calls on the derived is_phishing target; duplicate URLs removed before splitting",
        "total": _counts(df),
        "train": _counts(df.iloc[train_idx]),
        "val": _counts(df.iloc[val_idx]),
        "test": _counts(df.iloc[test_idx]),
        "index_overlap": overlap,
        "url_overlap": url_overlap,
        "domain_overlap": domain_overlap,
        "saved_files": {
            "indices": str(C.SPLIT_INDICES.relative_to(C.ROOT)),
            "train": str(C.TRAIN_PARQUET.relative_to(C.ROOT)),
            "val": str(C.VAL_PARQUET.relative_to(C.ROOT)),
            "test": str(C.TEST_PARQUET.relative_to(C.ROOT)),
        },
    }
    (C.REPORTS / "split_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    _write_split_md(report)
    return report


def _write_split_md(r: dict) -> None:
    md = f"""# Train / Validation / Test Split

- Seed: **{r['seed']}**
- Method: {r['method']}
- Duplicate URLs were removed before splitting; no URL or index appears in two partitions.

| Partition | Rows | Legitimate | Phishing | Legitimate % | Phishing % |
|---|---:|---:|---:|---:|---:|
| Total | {r['total']['rows']:,} | {r['total']['legitimate']:,} | {r['total']['phishing']:,} | {r['total']['legitimate_pct']} | {r['total']['phishing_pct']} |
| Train (70%) | {r['train']['rows']:,} | {r['train']['legitimate']:,} | {r['train']['phishing']:,} | {r['train']['legitimate_pct']} | {r['train']['phishing_pct']} |
| Validation (15%) | {r['val']['rows']:,} | {r['val']['legitimate']:,} | {r['val']['phishing']:,} | {r['val']['legitimate_pct']} | {r['val']['phishing_pct']} |
| Test (15%) | {r['test']['rows']:,} | {r['test']['legitimate']:,} | {r['test']['phishing']:,} | {r['test']['legitimate_pct']} | {r['test']['phishing_pct']} |

## Leakage checks

- Index overlap: `{r['index_overlap']}`
- Duplicate-URL overlap: `{r['url_overlap']}`
- Test domains: {r['domain_overlap']['test_domains']:,}; seen in training:
  {r['domain_overlap']['test_domains_seen_in_train']:,}
  ({r['domain_overlap']['test_pct_seen_domains']}%).
- Test rows whose registered domain also occurs in training:
  {r['domain_overlap']['test_rows_whose_domain_seen_in_train']:,}.

The random split is the primary evaluation protocol.  A separate domain-grouped
split (below) tests generalisation to unseen registered domains.

## Files

- `{r['saved_files']['indices']}`
- `{r['saved_files']['train']}`
- `{r['saved_files']['val']}`
- `{r['saved_files']['test']}`
"""
    (C.REPORTS / "split_report.md").write_text(md, encoding="utf-8")


def make_group_split(df: pd.DataFrame, force: bool = False) -> dict:
    """Domain-grouped 70/15/15 split for generalisation to unseen domains."""
    if C.GROUP_SPLIT_INDICES.exists() and not force:
        return json.loads((C.REPORTS / "group_split_report.json").read_text(encoding="utf-8"))
    groups = df["registered_domain"].astype(str).to_numpy()
    idx = np.arange(len(df))
    gss1 = GroupShuffleSplit(n_splits=1, train_size=0.70, random_state=C.SEED)
    train_idx, rest_idx = next(gss1.split(idx, groups=groups))
    gss2 = GroupShuffleSplit(n_splits=1, train_size=0.50, random_state=C.SEED)
    val_rel, test_rel = next(gss2.split(rest_idx, groups=groups[rest_idx]))
    val_idx, test_idx = rest_idx[val_rel], rest_idx[test_rel]
    for a in (train_idx, val_idx, test_idx):
        a.sort()
    out = pd.DataFrame({"row_id": idx, "split": "unused"})
    out.loc[train_idx, "split"] = "train"
    out.loc[val_idx, "split"] = "val"
    out.loc[test_idx, "split"] = "test"
    out = out.merge(df[["URL", "registered_domain", "label", C.TARGET]],
                    left_on="row_id", right_index=True, how="left")
    out.to_csv(C.GROUP_SPLIT_INDICES, index=False)
    train_dom = set(groups[train_idx])
    test_dom = set(groups[test_idx])
    report = {
        "seed": C.SEED,
        "method": "GroupShuffleSplit twice on registered_domain; no domain is shared by partitions",
        "train": _counts(df.iloc[train_idx]),
        "val": _counts(df.iloc[val_idx]),
        "test": _counts(df.iloc[test_idx]),
        "index_overlap": {
            "train_val": int(len(np.intersect1d(train_idx, val_idx))),
            "train_test": int(len(np.intersect1d(train_idx, test_idx))),
            "val_test": int(len(np.intersect1d(val_idx, test_idx))),
        },
        "domain_overlap": {
            "train_unique": len(train_dom),
            "test_unique": len(test_dom),
            "test_domains_seen_in_train": len(test_dom & train_dom),
        },
    }
    (C.REPORTS / "group_split_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8")
    (C.REPORTS / "group_split_report.md").write_text(
        "# Domain-grouped split\n\n```json\n" + json.dumps(report, indent=2) + "\n```\n",
        encoding="utf-8")
    return report


def load_splits(with_features: bool = True) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    frames = []
    for name in ("train", "val", "test"):
        df = pd.read_parquet(C.DATA_SPLITS / f"{name}.parquet")
        frames.append(df)
    return tuple(frames)


if __name__ == "__main__":
    df = pd.read_parquet(C.CLEAN_PARQUET)
    df = add_string_features(df, force=False)
    report = make_splits(df, force=True)
    make_group_split(df, force=True)
    print(json.dumps(report, indent=2))
