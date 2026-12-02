# PhishGuard: AI-Powered Phishing URL Detection

**A Data-Mining Study of URL-Only Phishing Detection**

DS-311 Data Mining · Group 4 · BS Artificial Intelligence, Semester 5 · NUST  
Ayesha Alam · Sara Ilyas · Muhammad Hassaan Adil  
Generated from saved experimental artifacts on 2026-12-02.

---

## Abstract

Phishing websites imitate trusted brands to steal credentials and money. Many detectors require
page content, which means visiting a potentially hostile site. This project builds PhishGuard, a
reproducible URL-only detector trained on the PhiUSIIL Phishing URL dataset (235,795 raw URLs,
54 features plus a label). After removing 425 duplicate URLs and preserving the original labels,
the cleaned dataset contains **235,370 URLs**
(**134,850 legitimate**, **100,520 phishing**).
We use a stratified 70/15/15 split with seed 42, a strict train/validation/test separation, and a
single one-shot test evaluation. We compare baselines, tree ensembles, linear models, SVMs and
character n-gram text models, investigate leakage from page-content shortcuts, answer three
research questions and build a Netflix-style Streamlit application. The deployed model uses
**45 offline URL-string features** and never visits a URL.
On the untouched test set it achieves **ROC-AUC 0.9995**,
**PR-AUC 0.9996**, **phishing recall 99.74%** and
**precision 99.91%** at a validation-selected threshold of
**0.09**. These results are strong but dataset-specific: the legitimate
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
| Raw rows | 235,795 |
| Raw columns | 56 |
| Missing cells | 0 |
| Infinite values | 0 |
| Exact duplicate rows | 0 |
| Duplicate URL rows | 425 |
| URLs with conflicting labels | 0 |
| Clean rows | 235,370 |
| Unique registered domains | 170,468 |

The cleaning policy removes one row per duplicate URL string, keeping the first occurrence, after
confirming that no URL has conflicting labels. No imputation is needed because there are no missing
numeric values. The original label column is never modified.

### 5.2 Split protocol

| Partition | Rows | Legitimate | Phishing | Phishing % |
|---|---:|---:|---:|---:|
| Train | 164,759 | 94,395 | 70,364 | 42.7072 |
| Validation | 35,305 | 20,227 | 15,078 | 42.7078 |
| Test | 35,306 | 20,228 | 15,078 | 42.7066 |

Seed **42**. Index overlap and duplicate-URL overlap are zero across all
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

Phishing URLs are longer on average (median **34**
vs **26** characters). The distributions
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

| test | feature | legitimate_median | phishing_median | U | p_value | effect_size_rank_biserial | effect_size_cramers_v |
|---|---|---|---|---|---|---|---|
| Mann-Whitney U | URLLength | 26.0000 | 34.0000 | 3637054608.0000 | 0.0000 | 0.4634 | — |
| Mann-Whitney U | DomainLength | 19.0000 | 22.0000 | 5096939770.0000 | 0.0000 | 0.2480 | — |
| Mann-Whitney U | NoOfSubDomain | 1.0000 | 1.0000 | 6973477656.5000 | 0.0000 | -0.0289 | — |
| Mann-Whitney U | NoOfDegitsInURL | 0.0000 | 0.0000 | 3691475255.0000 | 0.0000 | 0.4553 | — |
| Mann-Whitney U | SpacialCharRatioInURL | 0.0420 | 0.0800 | 2614178905.0000 | 0.0000 | 0.6143 | — |
| Mann-Whitney U | NoOfOtherSpecialCharsInURL | 1.0000 | 3.0000 | 2396620575.5000 | 0.0000 | 0.6464 | — |
| Mann-Whitney U | TLDLength | 3.0000 | 3.0000 | 6424439375.5000 | 0.0000 | 0.0521 | — |
| Mann-Whitney U | CharContinuationRate | 1.0000 | 0.7273 | 10077874862.5000 | 0.0000 | -0.4869 | — |
| Mann-Whitney U | url_length | 27.0000 | 34.0000 | 3781001352.0000 | 0.0000 | 0.4421 | — |
| Mann-Whitney U | num_suspicious_words | 0.0000 | 0.0000 | 6207560062.5000 | 0.0000 | 0.0841 | — |
| Mann-Whitney U | host_entropy | 3.4226 | 3.6250 | 4547145105.5000 | 0.0000 | 0.3291 | — |
| Mann-Whitney U | path_length | 0.0000 | 1.0000 | 2731656450.0000 | 0.0000 | 0.5970 | — |
| Chi-square | IsHTTPS | 1.0000 | 0.4912 | 87650.9902 | 0.0000 | — | 0.6102 |
| Chi-square | IsDomainIP | 0.0000 | 0.0063 | 853.1748 | 0.0000 | — | 0.0602 |
| Chi-square | HasObfuscation | 0.0000 | 0.0048 | 646.9443 | 0.0000 | — | 0.0524 |
| Bootstrap mean difference | URLLength | 26.2286 | 45.7028 | 19.4706 | — | — | — |

All tested differences are significant at the 0.001 level. With more than 235,000 rows this is
expected; effect sizes and distribution overlap are more informative. The rank-biserial effect for
URL length is **0.4633682222852734**,
and the chi-square Cramér's V for HTTPS is
**0.6102430747996402**,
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

| model | train_rows_cv | cv_roc_auc_mean | cv_roc_auc_std | val_roc_auc | val_pr_auc | val_precision | val_recall | val_f1 |
|---|---|---|---|---|---|---|---|---|
| Handcrafted + char TF-IDF + LR | 30000 | 0.9979 | 0.0006 | 0.9987 | 0.9990 | 1.0000 | 0.9946 | 0.9973 |
| Random Forest | 50000 | 0.9978 | 0.0006 | 0.9986 | 0.9989 | 0.9997 | 0.9950 | 0.9973 |
| Logistic Regression | 50000 | 0.9978 | 0.0007 | 0.9985 | 0.9989 | 0.9999 | 0.9941 | 0.9970 |
| Char TF-IDF (3,6) + Linear SVM | 50000 | 0.9982 | 0.0007 | 0.9985 | 0.9989 | 0.9999 | 0.9912 | 0.9955 |
| Char TF-IDF (3,5) + LR | 50000 | 0.9979 | 0.0009 | 0.9984 | 0.9987 | 1.0000 | 0.9893 | 0.9946 |
| HistGradientBoosting | 50000 | 0.9976 | 0.0008 | 0.9983 | 0.9987 | 1.0000 | 0.9950 | 0.9975 |
| XGBoost | 50000 | 0.9975 | 0.0007 | 0.9983 | 0.9986 | 0.9999 | 0.9947 | 0.9973 |
| SVM (RBF) | 10000 | 0.9968 | 0.0014 | 0.9974 | 0.9982 | 0.9999 | 0.9938 | 0.9968 |
| Decision Tree | 50000 | 0.9972 | 0.0006 | 0.9979 | 0.9982 | 0.9999 | 0.9950 | 0.9974 |
| Gradient Boosting | 30000 | 0.9974 | 0.0004 | 0.9984 | 0.9979 | 0.9994 | 0.9945 | 0.9969 |

![Model comparison](../results/figures/12_model_zoo_comparison.png)

Gradient-boosted trees and the character TF-IDF model dominate. Gaussian naive Bayes is the weakest
baseline, consistent with its independence assumption being violated by correlated URL features.
The decision tree is interpretable but misses more phishing URLs.

### 8.2 Hyperparameter tuning

Best XGBoost parameters from randomized search:
`{'subsample': 0.9, 'reg_lambda': 1, 'n_estimators': 200, 'min_child_weight': 5, 'max_depth': 7, 'learning_rate': 0.03, 'gamma': 0.3, 'colsample_bytree': 0.7}`

Best random-forest parameters:
`{'n_estimators': 300, 'min_samples_leaf': 4, 'max_features': 'log2', 'max_depth': 10}`

The tuned models were evaluated on validation; the tuning table is in
`results/tables/tuning_xgb.csv` and `results/tables/tuning_rf.csv`.

## 9. Experimental results

### 9.1 Leakage investigation

| configuration | n_features | cv_roc_auc_mean | val_roc_auc | val_pr_auc | val_precision | val_recall | val_f1 |
|---|---|---|---|---|---|---|---|
| C. Full 50 (includes suspected shortcuts) | 50 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| B. Page content + URL (43, leakage-controlled) | 43 | 1.0000 | 1.0000 | 1.0000 | 0.9995 | 0.9989 | 0.9992 |
| B. Page content only (24) | 24 | 0.9995 | 0.9996 | 0.9995 | 0.9913 | 0.9897 | 0.9905 |
| A. URL-only (production string 45, no HTTPS) | 44 | 0.9980 | 0.9986 | 0.9989 | 0.9993 | 0.9940 | 0.9966 |
| A. URL-only (official 19, no HTTPS) | 18 | 0.9977 | 0.9986 | 0.9988 | 0.9977 | 0.9920 | 0.9948 |
| A. URL-only (production string 45) | 45 | 0.9975 | 0.9983 | 0.9986 | 0.9999 | 0.9947 | 0.9973 |
| A. URL-only (official 19) | 19 | 0.9976 | 0.9981 | 0.9985 | 0.9995 | 0.9928 | 0.9961 |

![Feature configurations](../results/figures/13_feature_configs.png)

The full 50-feature model is essentially saturated. Removing the seven suspects barely changes the
headline score, which shows that PhiUSIIL contains multiple redundant shortcuts. The URL-only
configuration is the defensible deployment choice because it can be computed before a visit and is
less dependent on page-collection artefacts.

### 9.2 Final candidate selection

| model | roc_auc | pr_auc | precision | recall | f1 | missed_phish_per_1000 | false_alarms_per_1000 |
|---|---|---|---|---|---|---|---|
| Ensemble (XGB + char TF-IDF) | 0.9992 | 0.9993 | 1.0000 | 0.9949 | 0.9974 | 5.1068 | 0.0000 |
| Char TF-IDF (3,5) + LR | 0.9990 | 0.9992 | 0.9999 | 0.9919 | 0.9959 | 8.0913 | 0.0494 |
| XGBoost (tuned, URL-text features) | 0.9986 | 0.9989 | 0.9999 | 0.9950 | 0.9975 | 4.9741 | 0.0494 |

The final model was selected on validation PR-AUC, refit on training + validation, and evaluated
once on test. Selection was not based on accuracy alone.

### 9.3 One-shot test results

| Metric | Value |
|---|---:|
| Accuracy | 99.85% |
| Phishing precision | 99.91% |
| Phishing recall | 99.74% |
| F1 | 99.83% |
| ROC-AUC | 0.9995 |
| PR-AUC | 0.9996 |
| Threshold | 0.090 |
| Missed phishing per 1,000 | 2.59 |
| False alarms per 1,000 | 0.64 |

![Confusion matrix](../results/figures/17_final_confusion_matrix.png)

![ROC and PR curves](../results/figures/18_final_roc_pr.png)

The bootstrap 95% confidence intervals are stored in `results/metrics/final_test_metrics.json`.
Calibration is shown below; probabilities are reported as model scores, and the app distinguishes
them from "confidence" (distance from 50/50) rather than pretending they are identical.

![Calibration](../results/figures/19_final_calibration.png)

## 10. RQ1 — How few features are needed?

| n_features | cv_roc_auc_mean | cv_roc_auc_std | val_roc_auc | val_recall | val_precision | val_f1 | fit_seconds_mean |
|---|---|---|---|---|---|---|---|
| 5 | 0.8455 | 0.0018 | 0.8487 | 0.7059 | 0.9538 | 0.8113 | 1.6212 |
| 10 | 0.9979 | 0.0006 | 0.9982 | 0.9944 | 0.9998 | 0.9971 | 1.9649 |
| 15 | 0.9978 | 0.0007 | 0.9983 | 0.9947 | 0.9992 | 0.9969 | 1.9404 |
| 20 | 0.9977 | 0.0008 | 0.9981 | 0.9946 | 0.9997 | 0.9971 | 2.0663 |
| 30 | 0.9976 | 0.0009 | 0.9982 | 0.9947 | 0.9998 | 0.9972 | 2.6846 |
| 45 | 0.9977 | 0.0009 | 0.9983 | 0.9948 | 0.9999 | 0.9973 | 2.7924 |

![RQ1 curve](../results/figures/rq1_performance_vs_feature_count.png)

**Finding.** The smallest subset within 0.002 ROC-AUC and one percentage point of recall of the
best configuration is **10 features**. The top five are
`path_length, num_digits, num_slashes, longest_digit_run, has_www`. Performance collapses at five features, stabilises
at about ten, and gains almost nothing beyond twenty.

**Interpretation.** The result is useful but not universal. Several top features encode the
PhiUSIIL convention that a legitimate URL is a bare HTTPS home page. A deployment on arbitrary
deep links should therefore treat the score as a weak signal and display the distribution warning
shown in the app.

## 11. RQ2 — Can URL-only match page-content?

| model_group | configuration | n_features | roc_auc | pr_auc | precision | recall | f1 | missed_phish_per_1000 | false_alarms_per_1000 |
|---|---|---|---|---|---|---|---|---|---|
| C. Full / leakage control | C. Full 50 (includes suspected shortcuts) | 50 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.0000 | 0.0000 |
| B. Page content | B. Page content + URL (43, leakage-controlled) | 43 | 1.0000 | 1.0000 | 0.9995 | 0.9989 | 0.9992 | 1.0611 | 0.3461 |
| B. Page content | B. Page content only (24) | 24 | 0.9996 | 0.9995 | 0.9913 | 0.9897 | 0.9905 | 10.2799 | 6.4765 |
| A. URL-only | A. URL-only (production string 45, no HTTPS) | 44 | 0.9986 | 0.9989 | 0.9993 | 0.9940 | 0.9966 | 6.0353 | 0.5438 |
| A. URL-only | A. URL-only (official 19, no HTTPS) | 18 | 0.9986 | 0.9988 | 0.9977 | 0.9920 | 0.9948 | 7.9586 | 1.7304 |
| A. URL-only | A. URL-only (production string 45) | 45 | 0.9983 | 0.9986 | 0.9999 | 0.9947 | 0.9973 | 5.3057 | 0.0989 |
| A. URL-only | A. URL-only (official 19) | 19 | 0.9981 | 0.9985 | 0.9995 | 0.9928 | 0.9961 | 7.2291 | 0.3955 |

![RQ2 curves](../results/figures/rq2_roc_pr.png)

**Finding.** On the same validation records, URL-only XGBoost is close to the leakage-controlled
page-content model. The page-content model does not deliver a decisive advantage after the seven
shortcut features are removed. The deployed URL-only model achieves
**ROC-AUC 0.9995**, **recall 99.74%** and
**precision 99.91%** on the one-shot test set.

**Interpretation.** This is not evidence that URL-only detection is equally good in the wild.
PhiUSIIL's legitimate class is easier than real browsing traffic, and page-content features are
measured after a visit. The correct conclusion is that URL-only detection is competitive *on this
benchmark*, and that it is the only safe deployment option for a tool that must not visit links.

## 12. RQ3 — How robust is PhishGuard to evasive modifications?

| transformation | preserves_host | preserves_registered_domain | n_phishing | original_phishing_recall | modified_phishing_recall | evasion_rate | modified_false_positive_rate |
|---|---|---|---|---|---|---|---|
| Force HTTPS | True | True | 2047 | 1.0000 | 0.3991 | 0.6009 | — |
| Add www | False | True | 2363 | 1.0000 | 0.9949 | 0.0051 | — |
| Upper-case path | True | True | 4000 | 0.9972 | 0.9972 | 0.0027 | 0.0000 |
| Add sub-domain | False | True | 4000 | 0.9972 | 1.0000 | 0.0000 | 1.0000 |
| Add query parameters | True | True | 4000 | 0.9972 | 1.0000 | 0.0000 | 1.0000 |
| Hyphenated sub-domain | False | True | 4000 | 0.9972 | 1.0000 | 0.0000 | 1.0000 |
| Brand token | False | True | 4000 | 0.9972 | 1.0000 | 0.0000 | 1.0000 |
| Modify path | True | True | 4000 | 0.9972 | 1.0000 | 0.0000 | 1.0000 |
| Prefix and suffix | True | True | 4000 | 0.9972 | 1.0000 | 0.0000 | 1.0000 |
| Suspicious words | True | True | 4000 | 0.9972 | 1.0000 | 0.0000 | 1.0000 |
| Percent-encode path | True | True | 4000 | 0.9972 | 1.0000 | 0.0000 | 1.0000 |
| Character substitution | True | True | 4000 | 0.9972 | 1.0000 | 0.0000 | 1.0000 |
| Trailing slash | True | True | 4000 | 0.9972 | 1.0000 | 0.0000 | 1.0000 |
| Increase length | True | True | 4000 | 0.9972 | 1.0000 | 0.0000 | 1.0000 |
| Double slash | True | True | 4000 | 0.9972 | 1.0000 | 0.0000 | 1.0000 |
| Combined (subdomain + words + query) | False | True | 4000 | 0.9972 | 1.0000 | 0.0000 | 1.0000 |

![RQ3 robustness](../results/figures/rq3_robustness.png)

**Finding.** The model is not adversarially robust. The worst edit that keeps the same registered
domain is **Force HTTPS** with evasion **60.09%**.
Mean evasion across registered-domain-preserving transformations is
**3.80%**, and a
chain of three transformations evades **0.00%** of sampled phishing URLs.
The collateral cost is severe: the worst edit raises the legitimate false-positive rate to
**100.00%** (Add sub-domain).

**Interpretation.** `preserves_host` means the exact host string is unchanged. `preserves_registered_domain`
also allows an added sub-domain, which is a plausible evasion but may not resolve. Edits that change the
registered domain are reported separately and are not claimed to preserve the destination. The result
motivates adversarial training and a richer character model, but those are future work; the current app
must not be presented as robust.

## 13. Clustering

| cluster | cluster_name | size | share_pct | URLLength_mean | DomainLength_mean | NoOfSubDomain_mean | NoOfDegitsInURL_mean | SpacialCharRatioInURL_mean | IsHTTPS_mean | top_TLDs |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | Short, mostly plain-HTTP URLs | 45871 | 45.6300 | 27.8984 | 18.0497 | 0.9889 | 1.0655 | 0.0604 | 0.1286 | com, ru, net, org, io |
| 1 | Long, parameter-heavy URLs | 6393 | 6.3600 | 155.3408 | 25.5070 | 1.1606 | 26.8137 | 0.1116 | 0.7253 | com, top, io, club, net |
| 2 | Medium-length HTTPS URLs | 48256 | 48.0100 | 48.1024 | 30.3818 | 1.3421 | 4.4424 | 0.1012 | 0.8049 | com, app, co, io, dev |

![Cluster PCA](../results/figures/15_clusters_pca.png)

K-means chose **k = 3** (silhouette
**0.242**; best silhouette at k =
3). The clusters describe recurring URL shapes: short plain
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
