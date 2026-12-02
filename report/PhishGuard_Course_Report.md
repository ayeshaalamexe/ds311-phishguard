# PhishGuard: Phishing URL Miner — Course Report

DS-311 Data Mining · Group 4 · Ayesha Alam, Sara Ilyas, Muhammad Hassaan Adil

## Problem and motivation

Phishing sites imitate trusted brands to steal passwords and payment data. Many detectors need
page content, which means visiting a hostile site. We ask whether URL text alone can flag a new
link safely, and how much of the benchmark's performance survives leakage control and adversarial
edits.

## Data and cleaning

We use the PhiUSIIL dataset (UCI ID 967, CC BY 4.0): 235,795 raw URLs,
54 features plus a label. We remove 425 duplicate URL strings (none with conflicting labels),
leaving 235,370 rows: 134,850 legitimate
and 100,520 phishing. No values are missing. The original label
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

The final model is **Ensemble (XGB + char TF-IDF)**. On the untouched test set:

| Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---:|---:|---:|---:|---:|---:|
| 99.85% | 99.91% | 99.74% | 99.83% | 0.9995 | 0.9996 |

The full 50-feature model is saturated and contains page-content shortcuts. Removing seven suspects
(`URLSimilarityIndex`, `LineOfCode`, asset/reference counts) barely changes the score, showing
redundant leakage. The URL-only configuration is the defensible deployment choice.

## Research questions

**RQ1.** About **10** URL-string features retain almost all
validated performance; five features are not enough. The top five are
`path_length, num_digits, num_slashes, longest_digit_run, has_www`. Some winners encode PhiUSIIL's bare-home-page
template, so the result is benchmark-specific.

**RQ2.** URL-only performance is close to the leakage-controlled page-content model on this
benchmark. It is not proof of equivalence in the wild: the legitimate class is unusually
homogeneous, and page content requires a risky visit. The deployed model uses URL-only evidence.

**RQ3.** The model is not adversarially robust. Worst registered-domain-preserving edit:
**Force HTTPS**, evasion **60.09%**.
Chained edits evade **0.00%**. Edits that change the registered
domain are reported separately and not claimed to remain resolvable. The same edits can also wreck
legitimate traffic: the worst modified false-positive rate is
**100.00%**
(Add sub-domain).

## Clustering

K-means chose k = 3 (silhouette
0.242), describing short HTTP URLs, medium HTTPS URLs and long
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
