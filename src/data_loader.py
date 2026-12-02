"""Data acquisition, quality auditing and cleaning for the PhiUSIIL dataset."""
from __future__ import annotations

import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from . import config as C
from .url_features import registered_domain

COLUMN_MEANINGS = {
    "FILENAME": "Identifier of the stored page/URL record in the original dataset.",
    "URL": "Raw URL string (analysed as text only; never visited by this project).",
    "URLLength": "Number of characters in the URL.",
    "Domain": "Host/domain string extracted from the URL.",
    "DomainLength": "Number of characters in the domain.",
    "IsDomainIP": "1 if the host is an IP address, else 0.",
    "TLD": "Top-level domain (the suffix after the final dot).",
    "URLSimilarityIndex": "Similarity of the URL to legitimate URL patterns; high values are suspiciously predictive in PhiUSIIL.",
    "CharContinuationRate": "Rate at which consecutive characters continue a repeated pattern in the URL.",
    "TLDLegitimateProb": "Estimated probability that the TLD belongs to a legitimate site.",
    "URLCharProb": "Probability score of the URL's character composition.",
    "TLDLength": "Number of characters in the TLD.",
    "NoOfSubDomain": "Number of sub-domain labels in the host.",
    "HasObfuscation": "1 if the URL contains obfuscation/encoding, else 0.",
    "NoOfObfuscatedChar": "Count of obfuscated characters in the URL.",
    "ObfuscationRatio": "Obfuscated characters divided by URL length.",
    "NoOfLettersInURL": "Count of alphabetic characters in the URL.",
    "LetterRatioInURL": "Letters divided by URL length.",
    "NoOfDegitsInURL": "Count of digit characters (original column name keeps the dataset's spelling).",
    "DegitRatioInURL": "Digits divided by URL length.",
    "NoOfEqualsInURL": "Count of '=' characters.",
    "NoOfQMarkInURL": "Count of '?' characters.",
    "NoOfAmpersandInURL": "Count of '&' characters.",
    "NoOfOtherSpecialCharsInURL": "Count of special characters other than =, ?, &.",
    "SpacialCharRatioInURL": "Special characters divided by URL length (original spelling).",
    "IsHTTPS": "1 if the URL uses HTTPS, else 0.",
    "LineOfCode": "Lines of code in the fetched page (requires visiting the page).",
    "LargestLineLength": "Length of the longest line of page source (requires the page).",
    "HasTitle": "1 if the page has a title (requires the page).",
    "Title": "Page title text (requires the page; not used by the URL-only model).",
    "DomainTitleMatchScore": "Similarity between the domain and page title (requires the page).",
    "URLTitleMatchScore": "Similarity between the URL and page title (requires the page).",
    "HasFavicon": "1 if the page declares a favicon (requires the page).",
    "Robots": "1 if a robots resource is present (requires the page).",
    "IsResponsive": "1 if the page responds successfully (requires visiting it).",
    "NoOfURLRedirect": "Number of redirects observed (requires visiting the URL).",
    "NoOfSelfRedirect": "Number of self-redirects observed (requires visiting the URL).",
    "HasDescription": "1 if the page has a meta description (requires the page).",
    "NoOfPopup": "Number of pop-ups found on the page (requires the page).",
    "NoOfiFrame": "Number of iframes on the page (requires the page).",
    "HasExternalFormSubmit": "1 if a form submits to an external domain (requires the page).",
    "HasSocialNet": "1 if social-network links are present (requires the page).",
    "HasSubmitButton": "1 if the page contains a submit button (requires the page).",
    "HasHiddenFields": "1 if the page form has hidden fields (requires the page).",
    "HasPasswordField": "1 if the page contains a password field (requires the page).",
    "Bank": "1 if banking-related content is present (requires the page).",
    "Pay": "1 if payment-related content is present (requires the page).",
    "Crypto": "1 if cryptocurrency-related content is present (requires the page).",
    "HasCopyrightInfo": "1 if the page contains copyright text (requires the page).",
    "NoOfImage": "Number of images on the page (requires the page).",
    "NoOfCSS": "Number of CSS resources on the page (requires the page).",
    "NoOfJS": "Number of JavaScript resources on the page (requires the page).",
    "NoOfSelfRef": "Number of self-referencing links on the page (requires the page).",
    "NoOfEmptyRef": "Number of empty links on the page (requires the page).",
    "NoOfExternalRef": "Number of external links on the page (requires the page).",
    "label": "Original target: 1 = legitimate, 0 = phishing. Never modified by this project.",
    "is_phishing": "Derived target used for modelling: 1 = phishing, 0 = legitimate (= 1 - label).",
    "registered_domain": "Best-effort registrable domain used for grouped evaluation.",
}


def _json_default(obj):
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, (pd.Timestamp, datetime)):
        return obj.isoformat()
    return str(obj)


def load_raw(path=C.RAW_CSV) -> pd.DataFrame:
    """Load the original CSV, preserving every row and label."""
    df = pd.read_csv(path, encoding="utf-8", low_memory=False)
    df.columns = [str(c).replace("\ufeff", "").strip() for c in df.columns]
    for col in ("URL", "Domain", "TLD", "Title", "FILENAME"):
        if col in df.columns:
            df[col] = df[col].astype("string").fillna("").astype(str).str.strip()
    return df


def audit_raw(df: pd.DataFrame) -> dict:
    """Collect the data-quality evidence before any row is removed."""
    n = len(df)
    numeric = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c]) and c != "label"]
    missing = {c: int(df[c].isna().sum()) for c in df.columns if int(df[c].isna().sum()) > 0}
    inf_counts = {}
    for c in numeric:
        vals = pd.to_numeric(df[c], errors="coerce")
        k = int(np.isinf(vals).sum())
        if k:
            inf_counts[c] = k

    dup_rows = int(df.duplicated().sum())
    dup_urls = int(df.duplicated(subset=["URL"]).sum())
    url_labels = df.groupby("URL")["label"].nunique()
    conflicting = int((url_labels > 1).sum())

    label_counts = {int(k): int(v) for k, v in df["label"].value_counts().sort_index().items()}
    unknown_labels = int((~df["label"].isin([0, 1])).sum())

    url_len = df["URLLength"] if "URLLength" in df else df["URL"].str.len()
    per_label = {}
    for lab, grp in df.groupby("label"):
        per_label[int(lab)] = {
            "count": int(len(grp)),
            "url_length_mean": float(grp["URL"].str.len().mean()),
            "url_length_median": float(grp["URL"].str.len().median()),
            "url_length_max": int(grp["URL"].str.len().max()),
        }

    return {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "source": "PhiUSIIL Phishing URL Dataset (UCI ML Repository ID 967), CC BY 4.0",
        "raw_rows": int(n),
        "raw_columns": int(df.shape[1]),
        "numeric_feature_count": len(numeric),
        "duplicate_full_rows": dup_rows,
        "duplicate_url_rows": dup_urls,
        "unique_urls": int(df["URL"].nunique()),
        "urls_with_conflicting_labels": conflicting,
        "missing_value_columns": missing,
        "missing_value_cells": int(sum(missing.values())),
        "infinite_value_columns": inf_counts,
        "label_counts_original": label_counts,
        "unknown_label_rows": unknown_labels,
        "per_label_url_length": per_label,
        "url_length_min": int(df["URL"].str.len().min()),
        "url_length_max_dataset_column": int(url_len.max()),
        "domains_unique": int(df["Domain"].nunique()),
        "empty_url_rows": int((df["URL"].str.len() == 0).sum()),
        "urls_without_dot": int((~df["URL"].str.contains(r"\.", regex=True)).sum()),
        "label_mapping": {"1": "legitimate", "0": "phishing"},
    }


def clean(df: pd.DataFrame, audit: dict) -> tuple[pd.DataFrame, dict]:
    """Apply the documented cleaning policy and derive the modelling target.

    Policy
    ------
    1. Drop exact duplicate URLs, keeping the first occurrence.  All duplicates
       are checked for conflicting labels first; if any conflict existed we
       would quarantine them instead of silently picking one.
    2. Keep the original ``label`` untouched.  Add ``is_phishing = 1 - label``.
    3. Add ``registered_domain`` for grouped evaluation.
    4. No imputation: the raw data has no missing numeric values.
    """
    before = len(df)
    df = df.copy()
    if audit["urls_with_conflicting_labels"] == 0:
        df = df.drop_duplicates(subset=["URL"], keep="first").reset_index(drop=True)
    else:
        # Safety: never decide a label for a genuinely conflicting URL.
        conflicting_urls = df.groupby("URL")["label"].nunique()
        bad = set(conflicting_urls[conflicting_urls > 1].index)
        df = df[~df["URL"].isin(bad)].copy()
        df = df.drop_duplicates(subset=["URL"], keep="first").reset_index(drop=True)

    df["label"] = df["label"].astype(int)
    df[C.TARGET] = (1 - df["label"]).astype(int)
    df["registered_domain"] = df["Domain"].map(registered_domain).astype("string")

    after = len(df)
    audit["cleaning"] = {
        "policy": "Drop duplicate URL strings, keep first occurrence; preserve original labels; add derived is_phishing target.",
        "rows_removed_duplicate_urls": int(before - after),
        "rows_removed_conflicting_labels": int(audit["urls_with_conflicting_labels"]),
        "final_rows": int(after),
        "final_columns": int(df.shape[1]),
        "duplicate_urls_remaining": int(df.duplicated(subset=["URL"]).sum()),
        "missing_values_remaining": int(df.isna().sum().sum()),
        "class_counts_final": {
            "legitimate_label_1": int((df["label"] == 1).sum()),
            "phishing_label_0": int((df["label"] == 0).sum()),
            "phishing_target_1": int((df[C.TARGET] == 1).sum()),
            "legitimate_target_0": int((df[C.TARGET] == 0).sum()),
        },
        "class_percent_final": {
            "legitimate": round(100 * float((df["label"] == 1).mean()), 4),
            "phishing": round(100 * float((df["label"] == 0).mean()), 4),
        },
        "unique_registered_domains": int(df["registered_domain"].nunique()),
    }
    return df, audit


def data_dictionary() -> pd.DataFrame:
    rows = []
    for col, meaning in COLUMN_MEANINGS.items():
        if col in ("is_phishing", "registered_domain"):
            role = "derived"
        elif col == "label":
            role = "target"
        elif col in ("URL", "Domain", "TLD", "Title", "FILENAME"):
            role = "text/identifier"
        else:
            role = "numeric feature"
        rows.append({"column": col, "role": role, "meaning": meaning})
    return pd.DataFrame(rows)


def write_quality_report(audit: dict) -> None:
    path_json = C.REPORTS / "data_quality_report.json"
    path_json.write_text(json.dumps(audit, indent=2, default=_json_default), encoding="utf-8")
    c = audit["cleaning"]
    md = f"""# PhishGuard Data-Quality Report

Source: **{audit['source']}**

Generated: {audit['generated_at_utc']}

## 1. Raw data

| Check | Result |
|---|---|
| Rows | {audit['raw_rows']:,} |
| Columns | {audit['raw_columns']} |
| Numeric predictors | {audit['numeric_feature_count']} |
| Missing cells | {audit['missing_value_cells']} |
| Infinite values | {sum(audit['infinite_value_columns'].values())} |
| Exact duplicate rows | {audit['duplicate_full_rows']} |
| Duplicate URL rows | {audit['duplicate_url_rows']:,} |
| Unique URLs | {audit['unique_urls']:,} |
| URLs with conflicting labels | {audit['urls_with_conflicting_labels']} |
| Empty URL strings | {audit['empty_url_rows']} |
| Unknown labels | {audit['unknown_label_rows']} |
| Unique domains | {audit['domains_unique']:,} |
| Shortest URL | {audit['url_length_min']} characters |

Original label counts: **{audit['label_counts_original']}** (1 = legitimate, 0 = phishing).

## 2. Cleaning policy and result

{c['policy']}

- Rows removed because the URL string was duplicated: **{c['rows_removed_duplicate_urls']:,}**
- Rows quarantined for conflicting labels: **{c['rows_removed_conflicting_labels']}**
- Final rows: **{c['final_rows']:,}**
- Duplicate URLs remaining: **{c['duplicate_urls_remaining']}**
- Missing values remaining: **{c['missing_values_remaining']}**

Final classes: **{c['class_counts_final']}** ({c['class_percent_final']['legitimate']}% legitimate,
{c['class_percent_final']['phishing']}% phishing).  The original ``label`` column is preserved;
``is_phishing = 1 - label`` is an explicit derived target for modelling.

## 3. URL-length evidence by class

| Label | Count | Mean length | Median length | Max length |
|---|---|---|---|---|
| Legitimate (1) | {audit['per_label_url_length'][1]['count']:,} | {audit['per_label_url_length'][1]['url_length_mean']:.2f} | {audit['per_label_url_length'][1]['url_length_median']:.0f} | {audit['per_label_url_length'][1]['url_length_max']} |
| Phishing (0) | {audit['per_label_url_length'][0]['count']:,} | {audit['per_label_url_length'][0]['url_length_mean']:.2f} | {audit['per_label_url_length'][0]['url_length_median']:.0f} | {audit['per_label_url_length'][0]['url_length_max']} |

## 4. Decisions justified

1. **Drop one row per duplicate URL.** Duplicate strings can leak across a random split; removing them before splitting is the only way to keep the test set honest.
2. **Do not impute.** There are no missing numeric values, so any imputation would add noise.
3. **Keep both label columns.** The original target stays untouched; the derived target is documented and used only for modelling convenience.
4. **Keep text columns** (URL, Domain, TLD, Title, FILENAME) for EDA and URL-text models, but never feed the page title into the URL-only model.
"""
    (C.REPORTS / "data_quality_report.md").write_text(md, encoding="utf-8")


def load_clean() -> pd.DataFrame:
    if not C.CLEAN_PARQUET.exists():
        raise FileNotFoundError("Cleaned data not found. Run `python run.py clean` first.")
    return pd.read_parquet(C.CLEAN_PARQUET)


def prepare(force: bool = False) -> pd.DataFrame:
    """Run the full raw -> cleaned -> saved pipeline."""
    if C.CLEAN_PARQUET.exists() and not force:
        return pd.read_parquet(C.CLEAN_PARQUET)
    raw = load_raw()
    audit = audit_raw(raw)
    clean_df, audit = clean(raw, audit)
    clean_df.to_parquet(C.CLEAN_PARQUET, index=False, compression="zstd")
    clean_df.to_csv(C.CLEAN_CSV_GZ, index=False, compression="gzip")
    data_dictionary().to_csv(C.DATA_PROCESSED / "data_dictionary.csv", index=False)
    write_quality_report(audit)
    print(f"Cleaned data: {len(clean_df):,} rows -> {C.CLEAN_PARQUET}")
    return clean_df


if __name__ == "__main__":
    prepare(force=True)
