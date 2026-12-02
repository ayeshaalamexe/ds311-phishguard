# Exploratory Data Analysis

Dataset: **235,370** cleaned URLs, 57.3% legitimate / 42.7% phishing.

## Headline findings

- Median URL length: phishing **34** vs legitimate **26** characters.
- HTTPS: **100.0%** of legitimate URLs vs **49.1%** of phishing URLs.
- IP-address hosts: **0.63%** of phishing vs **0.00%** of legitimate URLs.

## Statistical tests

Mann-Whitney U tests compare the phishing and legitimate distributions without assuming normality. The rank-biserial effect size is positive when phishing values are larger.

| Feature | Legit median | Phishing median | p-value | Rank-biserial |
|---|---:|---:|---:|---:|
| URLLength | 26.00 | 34.00 | 0.000e+00 | 0.463 |
| NoOfDegitsInURL | 0.00 | 0.00 | 0.000e+00 | 0.455 |
| SpacialCharRatioInURL | 0.04 | 0.08 | 0.000e+00 | 0.614 |
| url_length | 27.00 | 34.00 | 0.000e+00 | 0.442 |
| num_suspicious_words | 0.00 | 0.00 | 0.000e+00 | 0.084 |

Chi-square tests for binary indicators:

| Feature | Chi-square | p-value | Cramer's V |
|---|---:|---:|---:|
| IsHTTPS | 87650.99 | 0.000e+00 | 0.610 |
| IsDomainIP | 853.17 | 1.484e-187 | 0.060 |
| HasObfuscation | 646.94 | 1.032e-142 | 0.052 |

All reported differences are statistically significant at the 0.001 level. With n > 235,000 this is expected; the effect sizes and the overlap in the plots matter more than p-values.

## Interpretation and caveats

- Phishing URLs are longer, use more digits and special characters, and are less likely to use HTTPS.
- The legitimate class is unusually narrow: most legitimate examples are short, bare `https://www.domain.tld` home pages. This creates template leakage that inflates random-split scores.
- Several page-content features (`URLSimilarityIndex`, `LineOfCode`, asset counts) separate the classes almost perfectly. They are investigated and removed in the leakage experiment.
- Effect sizes are large but the distributions still overlap; no single feature is a safe detector.

## Figures

All figures are in `results/figures/`:

- `01_class_distribution.png`
- `02_missing_values.png`
- `03_url_length_distribution.png`
- `04_special_characters.png`
- `05_https_by_class.png`
- `06_domain_analysis.png`
- `07_ip_obfuscation.png`
- `08_suspicious_tokens.png`
- `09_correlation_heatmap.png`
- `10_feature_distributions.png`
- `11_outliers.png`