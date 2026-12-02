# PhishGuard Data-Quality Report

Source: **PhiUSIIL Phishing URL Dataset (UCI ML Repository ID 967), CC BY 4.0**

Generated: 2026-12-02T15:43:40.756049+00:00

## 1. Raw data

| Check | Result |
|---|---|
| Rows | 235,795 |
| Columns | 56 |
| Numeric predictors | 50 |
| Missing cells | 0 |
| Infinite values | 0 |
| Exact duplicate rows | 0 |
| Duplicate URL rows | 425 |
| Unique URLs | 235,370 |
| URLs with conflicting labels | 0 |
| Empty URL strings | 0 |
| Unknown labels | 0 |
| Unique domains | 220,086 |
| Shortest URL | 14 characters |

Original label counts: **{0: 100945, 1: 134850}** (1 = legitimate, 0 = phishing).

## 2. Cleaning policy and result

Drop duplicate URL strings, keep first occurrence; preserve original labels; add derived is_phishing target.

- Rows removed because the URL string was duplicated: **425**
- Rows quarantined for conflicting labels: **0**
- Final rows: **235,370**
- Duplicate URLs remaining: **0**
- Missing values remaining: **0**

Final classes: **{'legitimate_label_1': 134850, 'phishing_label_0': 100520, 'phishing_target_1': 100520, 'legitimate_target_0': 134850}** (57.2928% legitimate,
42.7072% phishing).  The original ``label`` column is preserved;
``is_phishing = 1 - label`` is an explicit derived target for modelling.

## 3. URL-length evidence by class

| Label | Count | Mean length | Median length | Max length |
|---|---|---|---|---|
| Legitimate (1) | 134,850 | 27.23 | 27 | 58 |
| Phishing (0) | 100,945 | 46.24 | 34 | 6097 |

## 4. Decisions justified

1. **Drop one row per duplicate URL.** Duplicate strings can leak across a random split; removing them before splitting is the only way to keep the test set honest.
2. **Do not impute.** There are no missing numeric values, so any imputation would add noise.
3. **Keep both label columns.** The original target stays untouched; the derived target is documented and used only for modelling convenience.
4. **Keep text columns** (URL, Domain, TLD, Title, FILENAME) for EDA and URL-text models, but never feed the page title into the URL-only model.
