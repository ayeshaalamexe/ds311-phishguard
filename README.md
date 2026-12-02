# PhishGuard — AI-Powered Phishing URL Detection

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
- Raw: **235,795 rows × 56 columns**, 54 features plus the label.
- After removing **425 duplicate URLs** (none with conflicting labels):
  **235,370 rows** — **134,850 legitimate** and
  **100,520 phishing**.
- Original target: 1 = legitimate, 0 = phishing. The original `label` is preserved;
  `is_phishing = 1 - label` is an explicit derived modelling target.

## Reproducible split

| Partition | Rows | Legitimate | Phishing |
|---|---:|---:|---:|
| Train (70%) | 164,759 | 94,395 | 70,364 |
| Validation (15%) | 35,305 | 20,227 | 15,078 |
| Test (15%) | 35,306 | 20,228 | 15,078 |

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

Selected on validation: **Ensemble (XGB + char TF-IDF)**

| Test metric | Value |
|---|---:|
| Accuracy | 99.85% |
| Phishing precision | 99.91% |
| Phishing recall | 99.74% |
| F1 | 99.83% |
| ROC-AUC | 0.9995 |
| PR-AUC | 0.9996 |
| Threshold | 0.090 |
| Missed phishing / 1,000 | 2.59 |
| False alarms / 1,000 | 0.64 |

The threshold maximises F2 on validation, weighting phishing recall twice as heavily as precision.
A score below the threshold is **not** proof that a website is safe.

## Research questions

### RQ1 — How few features are needed?

The minimal subset that stays within 0.002 ROC-AUC and one percentage point of recall of the
best configuration is **10 URL-text features**. The top five
are `path_length, num_digits, num_slashes, longest_digit_run, has_www`. See
`results/research_questions/rq1_feature_count.csv`.

### RQ2 — Can URL-only match page-content?

The comparison is in `results/research_questions/rq2_model_comparison.csv`. URL-only performance
is close to the leakage-controlled page-content model on this dataset, but the result is an
upper bound: PhiUSIIL's legitimate URLs are unusually homogeneous, and page-content features
are measured after a visit. The deployed model is URL-only by design.

### RQ3 — How robust is it?

Worst registered-domain-preserving transformation: **Force HTTPS**, evasion rate
**60.09%**. Mean evasion across registered-domain-preserving
transformations: **3.80%**.
Chained evasion:
**0.00%**. See
`results/research_questions/rq3_transformations_with_combined.csv`.

## Clustering

K-means on phishing URLs chose **k = 3** with silhouette
**0.242** (best silhouette at k =
3). Clusters are descriptive patterns, not ground-truth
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
# Windows: .venv\Scripts\activate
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
#   P H I S H G U A R D _ A I - p h i s h i n g - U R L - d e t e c t o r  
 