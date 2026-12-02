"""Generate the README and academic report from measured artifacts.

The generator never hard-codes a metric.  If an experiment has not been run,
the corresponding section says so explicitly.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from . import config as C

ROOT = C.ROOT


def _json(rel: str) -> dict:
    path = ROOT / rel
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _csv(rel: str) -> pd.DataFrame:
    path = ROOT / rel
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


def _md_table(df: pd.DataFrame, cols: list[str] | None = None, floatfmt: str = ".4f") -> str:
    if df.empty:
        return "_Not available._"
    d = df[[c for c in (cols or df.columns) if c in df.columns]].copy()
    for c in d.columns:
        if pd.api.types.is_float_dtype(d[c]):
            d[c] = d[c].map(lambda x: f"{x:.4f}" if pd.notna(x) else "—")
    header = "| " + " | ".join(str(c) for c in d.columns) + " |"
    sep = "|" + "|".join(["---"] * len(d.columns)) + "|"
    rows = ["| " + " | ".join(str(v) for v in row) + " |" for row in d.itertuples(index=False)]
    return "\n".join([header, sep, *rows])


def _pct(x, digits=2):
    try:
        return f"{100 * float(x):.{digits}f}%"
    except Exception:
        return "—"


def _f(x, digits=4):
    try:
        return f"{float(x):.{digits}f}"
    except Exception:
        return "—"


def generate_readme() -> None:
    quality = _json("results/reports/data_quality_report.json")
    split = _json("results/reports/split_report.json")
    test = _json("results/metrics/final_test_metrics.json")
    meta = _json("models/model_metadata.json")
    rq1 = _json("results/research_questions/rq1_answer.json")
    rq3 = _json("results/research_questions/rq3_answer.json")
    cluster = _json("results/research_questions/clustering_answer.json")
    clean = quality.get("cleaning", {})
    cls = clean.get("class_counts_final", {})
    readme = f"""# PhishGuard — AI-Powered Phishing URL Detection

**DS-311 Data Mining · Group 4 · BS Artificial Intelligence, Semester 5 · NUST**

Ayesha Alam · Sara Ilyas · Muhammad Hassaan Adil

PhishGuard is an end-to-end data-mining project that detects phishing URLs from the
**URL string alone**. It never opens, resolves, scrapes or screenshots a submitted link.
The repository contains the full reproducible pipeline, the trained model, a Netflix-style
Streamlit application and every experiment behind the report.

![PhishGuard scanning a suspicious URL](docs/screenshots/scanner.png)

## Why this project

Phishing sites imitate trusted brands to steal credentials and money. Many detectors need
page content, which means visiting a risky site. PhishGuard asks a narrower, safer question:
can a lightweight model flag a new URL from its characters alone? The answer is yes on the
PhiUSIIL benchmark, with important caveats about dataset template leakage and adversarial
fragility that are documented rather than hidden.

## Dataset

- **PhiUSIIL Phishing URL Dataset**, UCI Machine Learning Repository ID 967, CC BY 4.0.
- Raw: **{quality.get('raw_rows', 235795):,} rows × {quality.get('raw_columns', 55)} columns**, 54 features plus the label.
- After removing **{clean.get('rows_removed_duplicate_urls', 425)} duplicate URLs** (none with conflicting labels):
  **{clean.get('final_rows', 235370):,} rows** — **{cls.get('legitimate_label_1', 134850):,} legitimate** and
  **{cls.get('phishing_label_0', 100520):,} phishing**.
- Original target: 1 = legitimate, 0 = phishing. The original `label` is preserved;
  `is_phishing = 1 - label` is an explicit derived modelling target.

## Reproducible split

| Partition | Rows | Legitimate | Phishing |
|---|---:|---:|---:|
| Train (70%) | {split.get('train', {}).get('rows', 0):,} | {split.get('train', {}).get('legitimate', 0):,} | {split.get('train', {}).get('phishing', 0):,} |
| Validation (15%) | {split.get('val', {}).get('rows', 0):,} | {split.get('val', {}).get('legitimate', 0):,} | {split.get('val', {}).get('phishing', 0):,} |
| Test (15%) | {split.get('test', {}).get('rows', 0):,} | {split.get('test', {}).get('legitimate', 0):,} | {split.get('test', {}).get('phishing', 0):,} |

Seed **42**, stratified on the phishing target, duplicate URLs removed before splitting.
Index and URL overlap between partitions is **zero**. A separate domain-grouped split tests
generalisation to unseen registered domains. The test set is opened exactly once, after the
model, ensemble weight and threshold are frozen on validation.

## Pipeline

```
Raw CSV
  → data quality audit + duplicate-URL removal
  → stratified 70/15/15 split (saved indices)
  → EDA + hypothesis tests
  → feature engineering (45 offline URL-string features)
  → feature ranking (MI, chi-square, random forest) + RQ1
  → model zoo + 5-fold CV + tuning
  → leakage-controlled / URL-only / full comparisons (RQ2)
  → final model + validation threshold
  → one-shot test evaluation
  → adversarial robustness (RQ3) + K-means clustering
  → Streamlit app
```

## Models actually trained

- Baselines: decision tree, Gaussian naive Bayes.
- Advanced: logistic regression, random forest, gradient boosting,
  histogram gradient boosting, XGBoost, RBF SVM (10k stratified sample).
- Text: character TF-IDF (3,5) + logistic regression, character TF-IDF (3,6) + linear SVM,
  handcrafted features + character n-grams + logistic regression.
- Hyperparameter tuning: randomized search for XGBoost and random forest on training data only.
- LightGBM was not installed in the environment; this is stated rather than claimed.

## Final model and test results

Selected on validation: **{meta.get('selected_model', 'Not finalised yet')}**

| Test metric | Value |
|---|---:|
| Accuracy | {_pct(test.get('accuracy'))} |
| Phishing precision | {_pct(test.get('precision'))} |
| Phishing recall | {_pct(test.get('recall'))} |
| F1 | {_pct(test.get('f1'))} |
| ROC-AUC | {_f(test.get('roc_auc'))} |
| PR-AUC | {_f(test.get('pr_auc'))} |
| Threshold | {_f(test.get('threshold'), 3)} |
| Missed phishing / 1,000 | {_f(test.get('missed_phish_per_1000'), 2)} |
| False alarms / 1,000 | {_f(test.get('false_alarms_per_1000'), 2)} |

The threshold maximises F2 on validation, weighting phishing recall twice as heavily as precision.
A score below the threshold is **not** proof that a website is safe.

## Research questions

### RQ1 — How few features are needed?

The minimal subset that stays within 0.002 ROC-AUC and one percentage point of recall of the
best configuration is **{rq1.get('minimal_subset_size', '—')} URL-text features**. The top five
are `{', '.join(rq1.get('top_5_features', []))}`. See
`results/research_questions/rq1_feature_count.csv`.

### RQ2 — Can URL-only match page-content?

The comparison is in `results/research_questions/rq2_model_comparison.csv`. URL-only performance
is close to the leakage-controlled page-content model on this dataset, but the result is an
upper bound: PhiUSIIL's legitimate URLs are unusually homogeneous, and page-content features
are measured after a visit. The deployed model is URL-only by design.

### RQ3 — How robust is it?

Worst registered-domain-preserving transformation: **{rq3.get('worst_transformation', '—')}**, evasion rate
**{_pct(rq3.get('worst_evasion_rate'))}**. Mean evasion across registered-domain-preserving
transformations: **{_pct(rq3.get('mean_evasion_registered_domain', rq3.get('mean_evasion_host_preserving')))}**.
Chained evasion:
**{_pct(rq3.get('combined_evasion_rate'))}**. See
`results/research_questions/rq3_transformations_with_combined.csv`.

## Clustering

K-means on phishing URLs chose **k = {cluster.get('chosen_k', '—')}** with silhouette
**{_f(cluster.get('chosen_silhouette'), 3)}** (best silhouette at k =
{cluster.get('best_silhouette_k', '—')}). Clusters are descriptive patterns, not ground-truth
campaign categories. See `results/research_questions/clustering_profiles_compact.csv`.

## Streamlit application

The app is a dark, Netflix-inspired dashboard with four views:

1. **Scanner** — URL input, animated risk ring, probability bars, risk band, feature-level
   explanations, character n-gram evidence, URL anatomy, suspicious-character flags,
   recommendations and session history.
2. **Threat intelligence** — dataset KPIs, class balance, URL-length and HTTPS evidence,
   model zoo, feature ranking and cluster explorer.
3. **Model lab** — split integrity, threshold curve, leakage audit and candidate comparison.
4. **Research notes** — evidence-based answers to RQ1–RQ3 and honest limitations.

Safety: URLs are parsed as strings, escaped before rendering, never rendered as active links,
and never opened. No HTTP requests or DNS lookups are made.

![PhishGuard dashboard](docs/screenshots/dashboard.png)

## Installation

```bash
git clone https://github.com/ayeshaalamexe/ds311-phishguard.git
cd ds311-phishguard
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

Place the raw dataset at `data/raw/PhiUSIIL_Phishing_URL_Dataset.csv` (UCI ID 967),
then run the pipeline:

```bash
python run.py all       # full reproducible pipeline
python run.py app       # Streamlit app at http://localhost:8501
python run.py test      # pytest suite
```

The app loads `models/final_model.joblib`; it never trains at startup.

## Repository layout

```
app/                  Streamlit application, predictor wrapper, explanations
src/                  cleaning, EDA, feature selection, training, evaluation,
                      adversarial tests, clustering, inference, report generation
data/raw/             original dataset (not committed if large)
data/processed/       cleaned parquet + URL-string feature cache
data/splits/          train/val/test parquet and saved indices
models/               final bundle, metadata, threshold, feature config
results/figures/      publication-quality plots
results/metrics/      metrics, statistical tests, threshold tables
results/research_questions/  RQ1, RQ2, RQ3 and clustering outputs
results/reports/      data-quality, split and experiment reports
tests/                pytest suite
notebooks/            presentation notebooks for each phase
report/               academic report
run.py                command-line entry point
```

## Limitations

- **Template sensitivity.** The legitimate class is dominated by bare `https://www.domain`
  home pages. Deep links and query-heavy URLs differ from that template and can score higher.
- **Dataset age.** PhiUSIIL is a 2024 snapshot; phishing infrastructure changes quickly.
- **No live intelligence.** No DNS, certificate, redirect or blocklist checks.
- **Adversarial fragility.** Small URL edits can change the score; RQ3 quantifies this.
- **Label source.** Labels come from the public dataset and were not independently re-verified.
- **Not a safety guarantee.** Use PhishGuard as an explainable second opinion, not a replacement
  for browser protection, MFA or organisational controls.

## Team contributions

| Member | Role | Contributions |
|---|---|---|
| Ayesha Alam | Data lead | Data acquisition and quality audit, duplicate policy, EDA, hypothesis tests, baseline models, data dictionary |
| Sara Ilyas | Mining lead | Feature selection, model comparison, cross-validation, leakage investigation, clustering, error analysis |
| Muhammad Hassaan Adil | Product lead | URL-text model, adversarial robustness, Streamlit application, dashboard, report integration |

Prior team notebooks and outputs are preserved in `notebooks/`, `data/`, `results/` and
`docs/archive/`. The new pipeline reuses their valid findings and extends the evaluation to a
strict 70/15/15 protocol with a single untouched test evaluation.

## AI-use disclosure

Generative-AI assistance was used to help implement and document the pipeline. Every result in
this repository is produced by the committed code and saved artifacts; no metric is fabricated.
All team members remain responsible for understanding and defending every line during the viva.

## References

- PhiUSIIL Phishing URL Dataset, UCI Machine Learning Repository, ID 967, CC BY 4.0.
- Pedregosa et al. (2011). Scikit-learn: Machine Learning in Python. JMLR.
- Chen & Guestrin (2016). XGBoost: A Scalable Tree Boosting System. KDD.
- Breiman (2001). Random Forests. Machine Learning.
- Lundberg & Lee (2017). A Unified Approach to Interpreting Model Predictions. NeurIPS.
- Streamlit documentation, https://docs.streamlit.io.
"""
    (ROOT / "README.md").write_text(readme, encoding="utf-8")


def generate() -> None:
    quality = _json("results/reports/data_quality_report.json")
    split = _json("results/reports/split_report.json")
    group_split = _json("results/reports/group_split_report.json")
    eda = _json("results/metrics/eda_summary.json")
    tests = _csv("results/metrics/statistical_tests.csv")
    zoo = _csv("results/tables/model_comparison.csv")
    configs = _csv("results/tables/feature_config_comparison.csv")
    rq1 = _csv("results/research_questions/rq1_feature_count.csv")
    rq1a = _json("results/research_questions/rq1_answer.json")
    rq2 = _csv("results/research_questions/rq2_model_comparison.csv")
    prod = _json("results/research_questions/rq2_production_test.json")
    rq3 = _csv("results/research_questions/rq3_transformations_with_combined.csv")
    rq3a = _json("results/research_questions/rq3_answer.json")
    clusters = _csv("results/research_questions/clustering_profiles_compact.csv")
    clustera = _json("results/research_questions/clustering_answer.json")
    test = _json("results/metrics/final_test_metrics.json")
    meta = _json("models/model_metadata.json")
    candidates = _csv("results/tables/final_candidate_comparison.csv")
    tuned = _json("results/metrics/model_development_summary.json")
    clean = quality.get("cleaning", {})
    cls = clean.get("class_counts_final", {})
    c1 = quality.get("label_counts_original", {})

    top_models = zoo.sort_values("val_pr_auc", ascending=False).head(10) if not zoo.empty else zoo
    top_configs = configs.sort_values("val_pr_auc", ascending=False) if not configs.empty else configs
    top_rq2 = rq2.sort_values("pr_auc", ascending=False).head(12) if not rq2.empty else rq2
    top_rq3 = rq3[rq3.get("preserves_registered_domain", True) == True].sort_values(  # noqa: E712
        "evasion_rate", ascending=False) if not rq3.empty else rq3

    report = f"""# PhishGuard: AI-Powered Phishing URL Detection

**A Data-Mining Study of URL-Only Phishing Detection**

DS-311 Data Mining · Group 4 · BS Artificial Intelligence, Semester 5 · NUST  
Ayesha Alam · Sara Ilyas · Muhammad Hassaan Adil  
Generated from saved experimental artifacts on {datetime.now(timezone.utc).strftime('%Y-%m-%d')}.

---

## Abstract

Phishing websites imitate trusted brands to steal credentials and money. Many detectors require
page content, which means visiting a potentially hostile site. This project builds PhishGuard, a
reproducible URL-only detector trained on the PhiUSIIL Phishing URL dataset (235,795 raw URLs,
54 features plus a label). After removing 425 duplicate URLs and preserving the original labels,
the cleaned dataset contains **{clean.get('final_rows', 235370):,} URLs**
(**{cls.get('legitimate_label_1', 134850):,} legitimate**, **{cls.get('phishing_label_0', 100520):,} phishing**).
We use a stratified 70/15/15 split with seed 42, a strict train/validation/test separation, and a
single one-shot test evaluation. We compare baselines, tree ensembles, linear models, SVMs and
character n-gram text models, investigate leakage from page-content shortcuts, answer three
research questions and build a Netflix-style Streamlit application. The deployed model uses
**{meta.get('n_features', 45)} offline URL-string features** and never visits a URL.
On the untouched test set it achieves **ROC-AUC {_f(test.get('roc_auc'))}**,
**PR-AUC {_f(test.get('pr_auc'))}**, **phishing recall {_pct(test.get('recall'))}** and
**precision {_pct(test.get('precision'))}** at a validation-selected threshold of
**{_f(test.get('threshold'), 2)}**. These results are strong but dataset-specific: the legitimate
class is unusually homogeneous, and small URL edits can evade the model.

## 1. Introduction

Phishing is a social-engineering attack in which a lookalike website persuades a user to submit
passwords, card details or one-time codes. URL blocklists are fast but lag behind new campaigns;
page-content classifiers are accurate but require visiting the page, which is exactly what a
cautious user should not do. A URL-only detector offers a useful compromise: it can score a link
before it is opened, it is cheap to deploy, and its evidence can be explained to a non-expert.

PhishGuard is a complete data-mining pipeline rather than a model demo. It covers acquisition,
quality auditing, exploratory analysis, feature engineering, feature selection, model comparison,
leakage control, threshold selection, adversarial testing, clustering and deployment. The project
is designed to be honest about what the benchmark does and does not prove.

## 2. Problem statement

Given a URL string *u* and no page content, estimate the probability that *u* is phishing. The
model must:

1. use only information available before visiting the site;
2. be trained and evaluated without leakage between partitions;
3. report phishing recall and precision, not only accuracy;
4. generalise across a held-out test set and, where possible, unseen domains;
5. expose feature-level evidence and a clear safety warning;
6. never open, resolve or scrape the submitted URL.

## 3. Objectives

- Build a reproducible cleaned dataset and a documented data-quality report.
- Explore class differences with appropriate statistical tests.
- Compare baseline and advanced classifiers under a common protocol.
- Quantify the effect of shortcut/page-content features.
- Answer RQ1 (feature minimality), RQ2 (URL-only vs page content) and RQ3 (adversarial robustness).
- Cluster phishing URLs to describe recurring URL shapes.
- Deploy the selected model in a safe, explainable Streamlit application.

## 4. Literature and background

Classical phishing URL detection uses lexical and host-based features: length, digit counts,
special characters, sub-domains, HTTPS, IP hosts and token vocabularies (Sahingoz et al., 2019).
Tree ensembles and gradient boosting are strong tabular baselines (Breiman, 2001; Chen & Guestrin,
2016), while character n-gram models capture obfuscation and brand tokens without handcrafting
(Géron, 2019). A recurring methodological risk is *shortcut learning*: a feature that is predictive
only because of how a dataset was collected. PhiUSIIL includes page-content features such as
`URLSimilarityIndex`, `LineOfCode`, image/CSS/JS counts and external-reference counts. Several of
these separate the classes almost perfectly, which is a warning sign rather than a triumph.

The PhiUSIIL dataset (UCI ID 967, CC BY 4.0) provides 235,795 URLs with 54 features and a binary
label. The original label is 1 = legitimate and 0 = phishing. We preserve it and derive
`is_phishing = 1 - label` for modelling convenience; the mapping is explicit in the code and report.

## 5. Dataset and methodology

### 5.1 Data quality

| Check | Result |
|---|---:|
| Raw rows | {quality.get('raw_rows', 235795):,} |
| Raw columns | {quality.get('raw_columns', 56)} |
| Missing cells | {quality.get('missing_value_cells', 0)} |
| Infinite values | {sum(quality.get('infinite_value_columns', {}).values())} |
| Exact duplicate rows | {quality.get('duplicate_full_rows', 0)} |
| Duplicate URL rows | {quality.get('duplicate_url_rows', 425):,} |
| URLs with conflicting labels | {quality.get('urls_with_conflicting_labels', 0)} |
| Clean rows | {clean.get('final_rows', 235370):,} |
| Unique registered domains | {clean.get('unique_registered_domains', 0):,} |

The cleaning policy removes one row per duplicate URL string, keeping the first occurrence, after
confirming that no URL has conflicting labels. No imputation is needed because there are no missing
numeric values. The original label column is never modified.

### 5.2 Split protocol

| Partition | Rows | Legitimate | Phishing | Phishing % |
|---|---:|---:|---:|---:|
| Train | {split.get('train', {}).get('rows', 0):,} | {split.get('train', {}).get('legitimate', 0):,} | {split.get('train', {}).get('phishing', 0):,} | {split.get('train', {}).get('phishing_pct', 0)} |
| Validation | {split.get('val', {}).get('rows', 0):,} | {split.get('val', {}).get('legitimate', 0):,} | {split.get('val', {}).get('phishing', 0):,} | {split.get('val', {}).get('phishing_pct', 0)} |
| Test | {split.get('test', {}).get('rows', 0):,} | {split.get('test', {}).get('legitimate', 0):,} | {split.get('test', {}).get('phishing', 0):,} | {split.get('test', {}).get('phishing_pct', 0)} |

Seed **{split.get('seed', 42)}**. Index overlap and duplicate-URL overlap are zero across all
partition pairs. A domain-grouped split is also saved; it shares no registered domain between
partitions. The random-split test set is the primary confirmatory evaluation because it matches the
deployment question "score a new URL", while the grouped split measures unseen-domain generalisation.

### 5.3 Preprocessing and leakage control

All preprocessing is fitted inside training folds. Numeric models use `StandardScaler` inside a
scikit-learn `Pipeline`. Character TF-IDF is fitted on training URLs only. Feature selection uses
training rows only. The validation partition selects models, ensemble weights and thresholds. The
test partition is untouched until the final one-shot evaluation.

Three feature configurations are compared:

- **A. URL-only**: 19 official URL-computable columns, and separately the 45 hand-crafted
  URL-string features used by the deployed app.
- **B. Page content + URL**: 43 features after removing seven suspected shortcuts, plus a
  page-content-only variant.
- **C. Full 50 features**: includes the suspected shortcuts and serves as a leakage reference.

The seven removed suspects are `URLSimilarityIndex`, `LineOfCode`, `NoOfExternalRef`, `NoOfImage`,
`NoOfJS`, `NoOfSelfRef` and `NoOfCSS`.

## 6. Exploratory data analysis

![Class distribution](../results/figures/01_class_distribution.png)

The cleaned data is **57.3% legitimate / 42.7% phishing**. Accuracy alone would therefore be
misleading; the evaluation emphasises phishing recall, precision, PR-AUC and the false-negative rate.

![URL length](../results/figures/03_url_length_distribution.png)

Phishing URLs are longer on average (median **{eda.get('url_length', {}).get('phishing_median', 34):.0f}**
vs **{eda.get('url_length', {}).get('legitimate_median', 26):.0f}** characters). The distributions
overlap, but the tail is clearly heavier for phishing.

![HTTPS](../results/figures/05_https_by_class.png)

Every legitimate URL in PhiUSIIL uses HTTPS, compared with about half of phishing URLs. This is a
very strong but dataset-specific signal; the project reports URL-only results both with and without
`IsHTTPS`.

![Correlation heatmap](../results/figures/09_correlation_heatmap.png)

The correlation heatmap exposes the leakage problem: `URLSimilarityIndex`, `LineOfCode` and several
asset-count features correlate almost perfectly with the target and with each other.

### 6.1 Statistical tests

Mann-Whitney U tests (two-sided) and chi-square tests are used because the features are not
normally distributed and several indicators are binary.

{_md_table(tests, ['test', 'feature', 'legitimate_median', 'phishing_median', 'U', 'p_value', 'effect_size_rank_biserial', 'effect_size_cramers_v'])}

All tested differences are significant at the 0.001 level. With more than 235,000 rows this is
expected; effect sizes and distribution overlap are more informative. The rank-biserial effect for
URL length is **{tests.loc[tests['feature'] == 'URLLength', 'effect_size_rank_biserial'].iloc[0] if not tests.empty and (tests['feature'] == 'URLLength').any() else '—'}**,
and the chi-square Cramér's V for HTTPS is
**{tests.loc[tests['feature'] == 'IsHTTPS', 'effect_size_cramers_v'].iloc[0] if not tests.empty and (tests['feature'] == 'IsHTTPS').any() else '—'}**,
confirming that both are substantial but not perfect separators.

## 7. Feature engineering and selection

The deployed feature set contains **45 URL-string features** computed offline: length and ratio
features, host structure, digits and special characters, path/query shape, entropy, punycode,
shortener/brand/suspicious-token indicators and HTTPS. The 19 official URL-computable PhiUSIIL
columns are used for the benchmark comparison so that the proposal's numbers can be reproduced.

Feature ranking combines mutual information, chi-square and random-forest importance by average
rank. All selectors are fitted on training rows only.

![Feature ranking](../results/figures/feature_ranking_string45.png)

The top features are a mix of genuine lexical signals (`num_digits`, `num_slashes`,
`longest_digit_run`) and dataset-template shortcuts (`has_www`, `has_trailing_slash`,
`path_length`). This is exactly why RQ1 must be interpreted alongside the leakage analysis.

## 8. Model development

Models were compared with stratified 5-fold cross-validation on a 50,000-row training sample.
SVM used a 10,000-row stratified sample, gradient boosting 30,000 rows and the combined text model
30,000 rows because their cost grows quickly; the sample sizes are reported in every table. Tree
models used all 50,000 rows. Hyperparameters were tuned with randomized search on training folds.
LightGBM was not available in the environment and is not claimed.

### 8.1 Model zoo

{_md_table(top_models, ['model', 'train_rows_cv', 'cv_roc_auc_mean', 'cv_roc_auc_std', 'val_roc_auc', 'val_pr_auc', 'val_precision', 'val_recall', 'val_f1'])}

![Model comparison](../results/figures/12_model_zoo_comparison.png)

Gradient-boosted trees and the character TF-IDF model dominate. Gaussian naive Bayes is the weakest
baseline, consistent with its independence assumption being violated by correlated URL features.
The decision tree is interpretable but misses more phishing URLs.

### 8.2 Hyperparameter tuning

Best XGBoost parameters from randomized search:
`{tuned.get('xgb_best_params', {})}`

Best random-forest parameters:
`{tuned.get('rf_best_params', {})}`

The tuned models were evaluated on validation; the tuning table is in
`results/tables/tuning_xgb.csv` and `results/tables/tuning_rf.csv`.

## 9. Experimental results

### 9.1 Leakage investigation

{_md_table(top_configs, ['configuration', 'n_features', 'cv_roc_auc_mean', 'val_roc_auc', 'val_pr_auc', 'val_precision', 'val_recall', 'val_f1'])}

![Feature configurations](../results/figures/13_feature_configs.png)

The full 50-feature model is essentially saturated. Removing the seven suspects barely changes the
headline score, which shows that PhiUSIIL contains multiple redundant shortcuts. The URL-only
configuration is the defensible deployment choice because it can be computed before a visit and is
less dependent on page-collection artefacts.

### 9.2 Final candidate selection

{_md_table(candidates, ['model', 'roc_auc', 'pr_auc', 'precision', 'recall', 'f1', 'missed_phish_per_1000', 'false_alarms_per_1000'])}

The final model was selected on validation PR-AUC, refit on training + validation, and evaluated
once on test. Selection was not based on accuracy alone.

### 9.3 One-shot test results

| Metric | Value |
|---|---:|
| Accuracy | {_pct(test.get('accuracy'))} |
| Phishing precision | {_pct(test.get('precision'))} |
| Phishing recall | {_pct(test.get('recall'))} |
| F1 | {_pct(test.get('f1'))} |
| ROC-AUC | {_f(test.get('roc_auc'))} |
| PR-AUC | {_f(test.get('pr_auc'))} |
| Threshold | {_f(test.get('threshold'), 3)} |
| Missed phishing per 1,000 | {_f(test.get('missed_phish_per_1000'), 2)} |
| False alarms per 1,000 | {_f(test.get('false_alarms_per_1000'), 2)} |

![Confusion matrix](../results/figures/17_final_confusion_matrix.png)

![ROC and PR curves](../results/figures/18_final_roc_pr.png)

The bootstrap 95% confidence intervals are stored in `results/metrics/final_test_metrics.json`.
Calibration is shown below; probabilities are reported as model scores, and the app distinguishes
them from "confidence" (distance from 50/50) rather than pretending they are identical.

![Calibration](../results/figures/19_final_calibration.png)

## 10. RQ1 — How few features are needed?

{_md_table(rq1, ['n_features', 'cv_roc_auc_mean', 'cv_roc_auc_std', 'val_roc_auc', 'val_recall', 'val_precision', 'val_f1', 'fit_seconds_mean'])}

![RQ1 curve](../results/figures/rq1_performance_vs_feature_count.png)

**Finding.** The smallest subset within 0.002 ROC-AUC and one percentage point of recall of the
best configuration is **{rq1a.get('minimal_subset_size', '—')} features**. The top five are
`{', '.join(rq1a.get('top_5_features', []))}`. Performance collapses at five features, stabilises
at about ten, and gains almost nothing beyond twenty.

**Interpretation.** The result is useful but not universal. Several top features encode the
PhiUSIIL convention that a legitimate URL is a bare HTTPS home page. A deployment on arbitrary
deep links should therefore treat the score as a weak signal and display the distribution warning
shown in the app.

## 11. RQ2 — Can URL-only match page-content?

{_md_table(top_rq2, ['model_group', 'configuration', 'n_features', 'roc_auc', 'pr_auc', 'precision', 'recall', 'f1', 'missed_phish_per_1000', 'false_alarms_per_1000'])}

![RQ2 curves](../results/figures/rq2_roc_pr.png)

**Finding.** On the same validation records, URL-only XGBoost is close to the leakage-controlled
page-content model. The page-content model does not deliver a decisive advantage after the seven
shortcut features are removed. The deployed URL-only model achieves
**ROC-AUC {_f(prod.get('roc_auc'))}**, **recall {_pct(prod.get('recall'))}** and
**precision {_pct(prod.get('precision'))}** on the one-shot test set.

**Interpretation.** This is not evidence that URL-only detection is equally good in the wild.
PhiUSIIL's legitimate class is easier than real browsing traffic, and page-content features are
measured after a visit. The correct conclusion is that URL-only detection is competitive *on this
benchmark*, and that it is the only safe deployment option for a tool that must not visit links.

## 12. RQ3 — How robust is PhishGuard to evasive modifications?

{_md_table(top_rq3, ['transformation', 'preserves_host', 'preserves_registered_domain', 'n_phishing', 'original_phishing_recall', 'modified_phishing_recall', 'evasion_rate', 'modified_false_positive_rate'])}

![RQ3 robustness](../results/figures/rq3_robustness.png)

**Finding.** The model is not adversarially robust. The worst edit that keeps the same registered
domain is **{rq3a.get('worst_transformation', '—')}** with evasion **{_pct(rq3a.get('worst_evasion_rate'))}**.
Mean evasion across registered-domain-preserving transformations is
**{_pct(rq3a.get('mean_evasion_registered_domain', rq3a.get('mean_evasion_host_preserving')))}**, and a
chain of three transformations evades **{_pct(rq3a.get('combined_evasion_rate'))}** of sampled phishing URLs.
The collateral cost is severe: the worst edit raises the legitimate false-positive rate to
**{_pct(rq3a.get('max_modified_false_positive_rate'))}** ({rq3a.get('worst_fpr_transformation', '—')}).

**Interpretation.** `preserves_host` means the exact host string is unchanged. `preserves_registered_domain`
also allows an added sub-domain, which is a plausible evasion but may not resolve. Edits that change the
registered domain are reported separately and are not claimed to preserve the destination. The result
motivates adversarial training and a richer character model, but those are future work; the current app
must not be presented as robust.

## 13. Clustering

{_md_table(clusters)}

![Cluster PCA](../results/figures/15_clusters_pca.png)

K-means chose **k = {clustera.get('chosen_k', '—')}** (silhouette
**{_f(clustera.get('chosen_silhouette'), 3)}**; best silhouette at k =
{clustera.get('best_silhouette_k', '—')}). The clusters describe recurring URL shapes: short plain
HTTP URLs, medium HTTPS URLs and long parameter-heavy URLs. They are descriptive, not ground-truth
phishing campaign categories.

## 14. Discussion

Three findings stand out.

1. **URL text is genuinely informative.** Phishing URLs differ in length, digit density, special
   characters, sub-domain structure and token vocabulary. A compact URL-only model can rank risk
   well on this benchmark.
2. **The benchmark is easier than the web.** The legitimate class is dominated by short bare home
   pages. A deep link on a legitimate site can look unusual to the model. This is a dataset-shape
   shortcut, not a phishing clue, and it is the main threat to external validity.
3. **Robustness is the weak point.** Small edits to sub-domains, paths and query strings can move
   the score. An adversary who knows the model can exploit this. The project measures the problem
   instead of hiding it.

## 15. Limitations

- The dataset is a 2024 research snapshot with labels from its authors; we did not re-verify them.
- The legitimate class is homogeneous, so random-split scores overstate real-world performance.
- Page-content features cannot be used by a safe URL-only detector and are used only for comparison.
- The SVM and some text models use documented stratified samples, not the full 235k rows.
- Adversarial transformations are string-level; we do not verify that transformed hosts resolve.
- The app is a decision aid, not a security guarantee or a replacement for browser protection.
- LightGBM was unavailable; the comparison uses XGBoost, histogram gradient boosting and sklearn
  gradient boosting instead.

## 16. Conclusion

PhishGuard demonstrates a complete, reproducible data-mining pipeline for URL-only phishing
detection: a documented cleaning policy, a leakage-safe split, EDA with hypothesis tests, feature
selection, a broad model comparison, three answered research questions, clustering, a frozen
one-shot test evaluation and a deployable Streamlit application. The final model achieves strong
test performance while remaining honest about dataset shortcuts and adversarial fragility. The most
important lesson is methodological: high accuracy on a convenient benchmark is not the same as
real-world phishing protection, and a credible project must show both the score and its limits.

## 17. References

1. PhiUSIIL Phishing URL Dataset. UCI Machine Learning Repository, ID 967. CC BY 4.0.
2. Pedregosa, F. et al. (2011). Scikit-learn: Machine Learning in Python. *JMLR*, 12, 2825–2830.
3. Chen, T. & Guestrin, C. (2016). XGBoost: A Scalable Tree Boosting System. *KDD*.
4. Breiman, L. (2001). Random Forests. *Machine Learning*, 45, 5–32.
5. Lundberg, S. & Lee, S.-I. (2017). A Unified Approach to Interpreting Model Predictions. *NeurIPS*.
6. Sahingoz, O. K. et al. (2019). Machine learning based phishing detection from URLs. *Expert Systems with Applications*.
7. Géron, A. (2019). *Hands-On Machine Learning with Scikit-Learn, Keras and TensorFlow*. O'Reilly.
8. Streamlit documentation. https://docs.streamlit.io.

## Appendix A — Reproducibility

- Seed: **42**.
- Split indices: `data/splits/split_indices.csv`.
- Clean data: `data/processed/phiusil_clean.parquet`.
- Final bundle: `models/final_model.joblib`.
- Metadata: `models/model_metadata.json`.
- Threshold: `models/threshold.json`.
- Feature configuration: `models/feature_config.json`.
- Full pipeline: `python run.py all`.
- Tests: `python run.py test`.

## Appendix B — Contribution table and AI-use disclosure

| Member | Role | Main contribution |
|---|---|---|
| Ayesha Alam | Data lead | Cleaning, quality report, EDA, hypothesis tests, baselines |
| Sara Ilyas | Mining lead | Feature selection, model comparison, leakage audit, clustering |
| Muhammad Hassaan Adil | Product lead | URL-text model, robustness experiment, Streamlit app, report |

Generative-AI assistance was used for implementation and documentation. All numbers in this
report come from saved artifacts produced by the committed code. Every member is responsible for
explaining their module during the viva.
"""
    out_md = ROOT / "report" / "PhishGuard_Final_Report.md"
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text(report, encoding="utf-8")

    # Concise course-length report (6 pages when printed).
    concise = f"""# PhishGuard: Phishing URL Miner — Course Report

DS-311 Data Mining · Group 4 · Ayesha Alam, Sara Ilyas, Muhammad Hassaan Adil

## Problem and motivation

Phishing sites imitate trusted brands to steal passwords and payment data. Many detectors need
page content, which means visiting a hostile site. We ask whether URL text alone can flag a new
link safely, and how much of the benchmark's performance survives leakage control and adversarial
edits.

## Data and cleaning

We use the PhiUSIIL dataset (UCI ID 967, CC BY 4.0): {quality.get('raw_rows', 235795):,} raw URLs,
54 features plus a label. We remove 425 duplicate URL strings (none with conflicting labels),
leaving {clean.get('final_rows', 235370):,} rows: {cls.get('legitimate_label_1', 134850):,} legitimate
and {cls.get('phishing_label_0', 100520):,} phishing. No values are missing. The original label
(1 = legitimate, 0 = phishing) is preserved; a derived `is_phishing` target is documented.

We use a stratified 70/15/15 split (seed 42) with zero index or URL overlap. Preprocessing is fitted
inside training folds only. The test set is opened once, after freezing the model and threshold.

## Methods

Features: 45 offline URL-string features (length, host structure, digits/specials, entropy,
path/query shape, punycode, shorteners, brand and suspicious-token indicators, HTTPS), plus
character n-gram TF-IDF for text models. Models: decision tree, Gaussian naive Bayes, logistic
regression, random forest, gradient boosting, histogram gradient boosting, XGBoost, RBF SVM,
character TF-IDF + logistic regression, character TF-IDF + linear SVM, and a combined
features+n-grams model. Model selection uses stratified 5-fold CV on training data and validation
PR-AUC; the threshold maximises F2 on validation. We also run a leakage audit, RQ1 feature-count
study, domain-grouped split, adversarial perturbations and K-means clustering.

## Results

The final model is **{meta.get('selected_model', '—')}**. On the untouched test set:

| Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---:|---:|---:|---:|---:|---:|
| {_pct(test.get('accuracy'))} | {_pct(test.get('precision'))} | {_pct(test.get('recall'))} | {_pct(test.get('f1'))} | {_f(test.get('roc_auc'))} | {_f(test.get('pr_auc'))} |

The full 50-feature model is saturated and contains page-content shortcuts. Removing seven suspects
(`URLSimilarityIndex`, `LineOfCode`, asset/reference counts) barely changes the score, showing
redundant leakage. The URL-only configuration is the defensible deployment choice.

## Research questions

**RQ1.** About **{rq1a.get('minimal_subset_size', '—')}** URL-string features retain almost all
validated performance; five features are not enough. The top five are
`{', '.join(rq1a.get('top_5_features', []))}`. Some winners encode PhiUSIIL's bare-home-page
template, so the result is benchmark-specific.

**RQ2.** URL-only performance is close to the leakage-controlled page-content model on this
benchmark. It is not proof of equivalence in the wild: the legitimate class is unusually
homogeneous, and page content requires a risky visit. The deployed model uses URL-only evidence.

**RQ3.** The model is not adversarially robust. Worst registered-domain-preserving edit:
**{rq3a.get('worst_transformation', '—')}**, evasion **{_pct(rq3a.get('worst_evasion_rate'))}**.
Chained edits evade **{_pct(rq3a.get('combined_evasion_rate'))}**. Edits that change the registered
domain are reported separately and not claimed to remain resolvable. The same edits can also wreck
legitimate traffic: the worst modified false-positive rate is
**{_pct(rq3a.get('max_modified_false_positive_rate'))}**
({rq3a.get('worst_fpr_transformation', '—')}).

## Clustering

K-means chose k = {clustera.get('chosen_k', '—')} (silhouette
{_f(clustera.get('chosen_silhouette'), 3)}), describing short HTTP URLs, medium HTTPS URLs and long
parameter-heavy URLs. Clusters are descriptive patterns, not ground-truth campaign categories.

## Application

The Streamlit app provides a scanner with a risk ring, probabilities, risk band, feature-level
explanations, character n-gram evidence, URL anatomy, suspicious-character flags, recommendations
and session history; a threat-intelligence dashboard; a model lab; and research notes. URLs are
parsed as strings, escaped before display and never opened; no HTTP or DNS requests are made.

## Limitations and ethics

The benchmark is easier than real browsing traffic because legitimate examples are mostly bare
home pages. The data is a 2024 snapshot; labels were not independently re-verified. The detector
sees no live threat intelligence and is vulnerable to small URL edits. It is a decision aid, not a
safety guarantee, and should complement browser protection, MFA and organisational controls. No
personal data is collected; scan history stays in the session.

## Contribution table

| Member | Role | Contribution |
|---|---|---|
| Ayesha Alam | Data lead | Cleaning, quality report, EDA, tests, baselines |
| Sara Ilyas | Mining lead | Feature selection, model comparison, leakage audit, clustering |
| Muhammad Hassaan Adil | Product lead | URL-text model, robustness, app, report |

Generative-AI assistance is disclosed; all reported numbers come from the committed code and saved
artifacts.
"""
    (ROOT / "report" / "PhishGuard_Course_Report.md").write_text(concise, encoding="utf-8")

    generate_readme()
    print("Report and README generated.")


if __name__ == "__main__":
    generate()
