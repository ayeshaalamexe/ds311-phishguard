"""Create the five presentation notebooks for the PhishGuard pipeline.

The notebooks are intentionally thin: they read the artifacts produced by the
`src` pipeline and visualise them, so re-running a notebook never retrains a
model or touches the test partition.
"""
from __future__ import annotations

import sys
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "notebooks"
OUT.mkdir(exist_ok=True)

SETUP = """import json, sys
from pathlib import Path

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd
from IPython.display import Image, Markdown, display

pd.set_option("display.max_columns", 40)
pd.set_option("display.width", 140)
FIG = ROOT / "results" / "figures"
TAB = ROOT / "results" / "tables"
RQ = ROOT / "results" / "research_questions"

def show_fig(name, width=900):
    path = FIG / name
    if path.exists():
        display(Image(filename=str(path), width=width))
    else:
        print(f"[missing figure] {name}; run the matching pipeline phase.")

def read_json(rel):
    path = ROOT / rel
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
"""


def nb(cells, title):
    notebook = nbf.v4.new_notebook()
    notebook["cells"] = cells
    notebook["metadata"] = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
        "title": title,
    }
    return notebook


def md(text):
    return nbf.v4.new_markdown_cell(text)


def code(text):
    return nbf.v4.new_code_cell(text)


notebooks = {}

notebooks["01_project_overview.ipynb"] = nb([
    md("""# PhishGuard: project overview

**DS-311 Data Mining, Group 4**  
Ayesha Alam, Sara Ilyas, Muhammad Hassaan Adil

PhishGuard decides whether a URL is phishing **from its characters alone**. The deployed
scanner never opens the link, resolves DNS, follows a redirect, scrapes a page or renders
the submitted URL as a clickable link.

This notebook explains the repository layout and the evidence trail. The scientific
results are produced by the `src/` pipeline and reproduced in notebooks 05?08."""),
    code(SETUP),
    md("## Research questions\n\n1. **RQ1:** How few URL-string features are needed before performance collapses?\n2. **RQ2:** Does page content beat URL-only evidence once shortcut features are removed?\n3. **RQ3:** How fragile is the frozen model to URL edits that keep the registered domain?\n\n## Safety rules\n\n- URLs are untrusted text; no network I/O.\n- The submitted URL is HTML-escaped and never shown as an active link.\n- The test partition is opened once, after model, ensemble weight and threshold are frozen."""),
    code("""from src import config as C

print("Project root:", C.ROOT)
print("Seed:", C.SEED, "| split:", C.TRAIN_FRAC, C.VAL_FRAC, C.TEST_FRAC)
print("URL-string features:", len(C.STRING_FEATURES))
print("Official URL-only columns:", len(C.DATASET_URL_FEATURES))
print("Leakage-controlled columns:", len(C.LEAKAGE_CONTROLLED_FEATURES))
print("Leakage suspects:", C.LEAKAGE_SUSPECTS)"""),
    code("""import platform
import pandas, numpy, sklearn, xgboost, streamlit

for name, mod in [("python", platform.python_version()), ("pandas", pandas.__version__),
                  ("numpy", numpy.__version__), ("scikit-learn", sklearn.__version__),
                  ("xgboost", xgboost.__version__), ("streamlit", streamlit.__version__)]:
    print(f"{name:>14}: {mod}")"""),
    md("## Repository map\n\n| Path | Purpose |\n|---|---|\n| `src/` | cleaning, EDA, feature selection, training, evaluation, inference |\n| `app/` | Netflix-style Streamlit scanner |\n| `data/` | raw CSV, cleaned parquet, splits, feature cache |\n| `models/` | frozen production bundle, threshold, metadata |\n| `results/` | figures, tables, metrics, research-question answers |\n| `tests/` | automated integrity, inference and safety tests |\n| `notebooks/` | team notebooks plus this reproducible presentation set |"),
    code("""split = read_json("results/reports/split_report.json")
if split:
    rows = []
    for part in ("train", "val", "test"):
        d = split[part]
        rows.append({"partition": part, "rows": d["rows"], "legitimate": d["legitimate"],
                     "phishing": d["phishing"], "phishing_%": d["phishing_pct"]})
    display(pd.DataFrame(rows))
    print("URL overlap:", split["url_overlap"], "| index overlap:", split["index_overlap"])
else:
    print("Run `python run.py split` first.")"""),
    md("""## Reading order

1. **02_data_lead.ipynb** ? prior team data audit and leakage scan.
2. **03_mining_lead.ipynb** ? prior team feature selection and clustering.
3. **04_product_lead.ipynb** ? prior team product prototype.
4. **05_data_preparation.ipynb** ? the leakage-safe 70/15/15 split used here.
5. **06_eda.ipynb** ? class differences and hypothesis tests.
6. **07_modeling.ipynb** ? model zoo, feature configurations and frozen test result.
7. **08_research_questions.ipynb** ? RQ1?RQ3 and phishing clusters.

The prior notebooks are preserved unchanged. The new notebooks report the stricter
protocol used for the final model."""),
], "Project overview")

notebooks["05_data_preparation.ipynb"] = nb([
    md("""# 05 ? Data preparation and leakage-safe split

The official PhiUSIIL target is `label = 1` for legitimate and `0` for phishing. We preserve
that column and derive `is_phishing = 1 - label` explicitly.

Duplicate URLs are removed **before** splitting. The split is stratified 70/15/15 with seed 42,
and every partition is written to disk so that the same rows are reused by every experiment."""),
    code(SETUP),
    code("""from src import config as C

quality = read_json("results/reports/data_quality_report.json")
print(json.dumps(quality, indent=2)[:3000])"""),
    code("""clean = pd.read_parquet(C.CLEAN_PARQUET)
print("clean rows:", len(clean))
print("duplicate URLs:", int(clean["URL"].duplicated().sum()))
print("missing cells:", int(clean.isna().sum().sum()))
print("label counts:", clean["label"].value_counts().to_dict())
print("derived target counts:", clean["is_phishing"].value_counts().to_dict())
assert (clean["is_phishing"] == 1 - clean["label"]).all()"""),
    md("""## Why deduplicate before splitting?

If the same URL appeared in train and test, a memorising model could score it perfectly.
Removing duplicate URLs first makes the split a test of generalisation to URL strings the
model has not seen. Index and URL overlap are checked programmatically."""),
    code("""parts = {n: pd.read_parquet(C.DATA_SPLITS / f"{n}.parquet") for n in ("train", "val", "test")}
summary = pd.DataFrame({
    n: {"rows": len(d), "legitimate": int((d.is_phishing == 0).sum()),
        "phishing": int((d.is_phishing == 1).sum()),
        "phishing_%": round(100 * d.is_phishing.mean(), 3)}
    for n, d in parts.items()
}).T
display(summary)
for a, b in [("train", "val"), ("train", "test"), ("val", "test")]:
    assert set(parts[a].URL).isdisjoint(parts[b].URL)
print("No URL occurs in two partitions.")"""),
    code("""idx = pd.read_csv(C.SPLIT_INDICES)
print(idx.groupby("split").size())
display(idx.head())
assert idx.URL.is_unique and idx.row_id.is_unique"""),
    md("## URL-string feature engineering\n\n45 features are computed from the raw characters. The most important groups are length,\ndigit/special-character counts, host structure, HTTPS, token and path shape. None of them\nrequires a page visit."),
    code("""from src.url_features import features_table

examples = [
    "https://www.google.com",
    "https://github.com/openai/openai-python",
    "http://www.paypal.com.verify-account.secure-login.tk/session",
    "http://192.168.4.21/account/login/verify?session=8f3a2c",
]
feat = features_table(examples)
display(feat[["url_length", "num_digits", "num_slashes", "path_length", "is_https",
              "has_www", "num_suspicious_words", "is_ip"]].assign(url=examples))"""),
    code("""show_fig("01_class_distribution.png", 760)
show_fig("02_missing_values.png", 760)"""),
    md("""## Takeaway\n\nThe cleaned data contains **235,370 URLs** after removing **425 duplicate URLs**. All
partitions are stratified and disjoint. The feature cache is keyed by URL so that processing
a split cannot overwrite the cache with a smaller partition."""),
], "Data preparation")

notebooks["06_eda.ipynb"] = nb([
    md("""# 06 ? Exploratory data analysis

The EDA is descriptive. It motivates the modelling choices but is not used to tune the
test score. Figures and test statistics are written by `python -m src.eda`."""),
    code(SETUP),
    code("""eda = read_json("results/metrics/eda_summary.json")
print("rows:", eda["rows"], "| columns:", eda["columns"])
print("class counts:", eda["class_counts"])
print("median URL length: legitimate", eda["url_length"]["legitimate_median"],
      "| phishing", eda["url_length"]["phishing_median"])
print("HTTPS share: legitimate", eda["https_rate"]["legitimate_pct"],
      "% | phishing", eda["https_rate"]["phishing_pct"], "%")
print("IP hosts: legitimate", eda["ip_host_pct"]["legitimate"],
      "% | phishing", eda["ip_host_pct"]["phishing"], "%")"""),
    code("""stats = pd.read_csv(ROOT / "results/metrics/statistical_tests.csv")
display(stats.round(4))"""),
    md("""## Class distributions

Legitimate URLs are short, overwhelmingly HTTPS, and mostly bare `https://www.domain`
home pages. Phishing URLs are longer, more digit-heavy, and often use paths, queries and
non-HTTPS schemes. This is a real signal, but it is also a **template**: a deep legitimate
link can resemble the phishing class. The app warns about this distribution shift."""),
    code("show_fig('03_url_length_distribution.png')"),
    code("show_fig('04_special_characters.png')"),
    code("show_fig('05_https_by_class.png')"),
    code("show_fig('06_domain_analysis.png')"),
    code("show_fig('07_ip_obfuscation.png')"),
    code("show_fig('08_suspicious_tokens.png')"),
    md("""## Correlation and outliers\n\nOnly a few feature pairs exceed |r| = 0.9, so the tree models are not dominated by exact
duplicates. Outlier clipping is used only for clustering, not for the classifier."""),
    code("show_fig('09_correlation_heatmap.png')"),
    code("show_fig('10_feature_distributions.png')"),
    code("show_fig('11_outliers.png')"),
    code("""outliers = pd.read_csv(TAB / "outlier_summary.csv")
display(outliers.round(3))"""),
    md("""## Takeaway\n\nThe classes are separable in this benchmark. That makes high scores easy to obtain and
makes leakage control essential: a near-perfect result is only interesting if the features
are legitimate for the deployment setting."""),
], "Exploratory data analysis")

notebooks["07_modeling.ipynb"] = nb([
    md("""# 07 ? Model development and one-shot test

Protocol:

- model comparison on a stratified **50,000-row training sample** with stratified 5-fold CV;
- SVM and the combined text model use smaller disclosed samples;
- hyperparameters tuned on training only;
- model, ensemble weight and threshold chosen on **validation**;
- final model refit on train + validation;
- test evaluated **once**, after freezing."""),
    code(SETUP),
    code("""zoo = pd.read_csv(TAB / "model_comparison.csv")
display(zoo.sort_values("val_pr_auc", ascending=False).round(4))"""),
    code("show_fig('12_model_zoo_comparison.png')"),
    md("""## Feature configurations (RQ2 evidence)\n\nAll rows use the same XGBoost family and the same split. `A` is URL-only, `B` is page-content
plus URL after removing the seven leakage suspects, and `C` is the full 50-feature set."""),
    code("""cfg = pd.read_csv(TAB / "feature_config_comparison.csv")
display(cfg[["configuration", "n_features", "cv_roc_auc_mean", "val_roc_auc", "val_pr_auc",
             "val_recall", "val_precision", "val_missed_phish_per_1000",
             "val_false_alarms_per_1000"]].sort_values("val_pr_auc", ascending=False).round(4))"""),
    code("show_fig('13_feature_configs.png')"),
    code("""tuning = pd.read_csv(TAB / "tuning_xgb.csv")
display(tuning.head(5))"""),
    code("""summary = read_json("results/metrics/model_development_summary.json")
print("Best XGBoost parameters:", json.dumps(summary.get("xgb_best_params", {}), indent=2))"""),
    md("""## Frozen threshold and final test result\n\nThe threshold maximises F2 on validation, weighting phishing recall twice as heavily as
precision. The test metrics below are read from the frozen artifact; they are not recomputed
inside this notebook."""),
    code("""thr = read_json("models/threshold.json")
if thr:
    print("threshold:", thr["threshold"], "| policy:", thr["policy"])
    display(pd.DataFrame([thr["validation_metrics_at_threshold"]]).round(4))
else:
    print("Run `python run.py finalize` first.")"""),
    code("""test = read_json("results/metrics/final_test_metrics.json")
if test:
    keep = ["model", "threshold", "accuracy", "precision", "recall", "f1", "roc_auc",
            "pr_auc", "missed_phish_per_1000", "false_alarms_per_1000", "test_rows"]
    display(pd.DataFrame([{k: test.get(k) for k in keep}]).round(4))
    display(pd.DataFrame(test.get("bootstrap_95ci", {})).T.round(4))
else:
    print("Final test metrics are not available yet.")"""),
    code("show_fig('17_final_confusion_matrix.png', 640)"),
    code("show_fig('18_final_roc_pr.png')"),
    code("show_fig('19_final_calibration.png', 700)"),
    md("""## Honest reading\n\nThe full 50-feature model reaches a perfect validation score because it contains page-derived
shortcut features. Removing them costs little on this benchmark, but the 43-feature
page-content model still requires visiting a page. The deployed model therefore uses only
the 45 offline URL-string features. Its test score is lower than the leakage-contaminated
1.000, and that is the point."""),
], "Model development")

notebooks["08_research_questions.ipynb"] = nb([
    md("""# 08 ? Research questions, robustness and clustering

This notebook collects the evidence for RQ1?RQ3 and the descriptive K-means analysis.
Every number is read from a pipeline artifact."""),
    code(SETUP),
    md("""## RQ1 ? How few features are enough?

A forward-style experiment evaluates nested subsets of the 45 URL-string features. The
practical minimum is the smallest subset that stays within a small tolerance of the full
model's validation ROC-AUC."""),
    code("""rq1 = read_json("results/research_questions/rq1_answer.json")
print(json.dumps(rq1, indent=2))"""),
    code("""curve = pd.read_csv(RQ / "rq1_feature_count.csv")
display(curve.round(4))"""),
    code("show_fig('rq1_performance_vs_feature_count.png')"),
    code("show_fig('rq1_feature_importance.png')"),
    code("""ranking = pd.read_csv(RQ / "rq1_feature_ranking.csv")
display(ranking.head(15).round(4))"""),
    md("""**Caveat.** The winning features (`has_www`, `has_trailing_slash`, `path_length`) partly
encode the PhiUSIIL legitimate template. Ten features are enough for this benchmark, not a
universal law of phishing."""),
    md("""## RQ2 ? URL-only vs page content

Page-content features are measured after a page visit. They are compared only as an
upper-bound reference, never as a deployment option."""),
    code("""rq2 = pd.read_csv(RQ / "rq2_model_comparison.csv")
display(rq2.round(4))
prod = read_json("results/research_questions/rq2_production_test.json")
if prod:
    display(pd.DataFrame([prod]).round(4))"""),
    code("show_fig('rq2_roc_pr.png')"),
    md("""**Reading.** The 43-feature page-content model is slightly better on validation, but the
difference is small and the feature set is unavailable to a scanner that refuses to visit the
page. The URL-only production model is the defensible headline; the page-content result is an
upper bound under an unsafe data-collection assumption."""),
    md("""## RQ3 - Adversarial robustness

Transformations either keep the exact host (`preserves_host`) or keep the registrable domain
while adding a sub-domain (`preserves_registered_domain`). The latter is a plausible evasion
but is not guaranteed to resolve. Evasion means the phishing probability falls below the
frozen threshold."""),
    code("""rq3 = read_json("results/research_questions/rq3_answer.json")
print(json.dumps(rq3, indent=2))"""),
    code("""r3 = pd.read_csv(RQ / "rq3_transformations_with_combined.csv")
display(r3.round(4))"""),
    code("show_fig('rq3_robustness.png')"),
    md("""**Caveat.** The experiment measures model behaviour on modified strings, not whether a
browser would still resolve the URL. Edits that change the registered domain are reported
separately and are not claimed to preserve the destination. Sub-domain edits also cause a
large false-positive increase on legitimate URLs; the table reports this collateral cost."""),
    md("""## Phishing clusters (descriptive)

K-means on standardised and clipped URL features of phishing URLs. The elbow and silhouette
diagnostics choose `k`. Clusters are descriptive patterns, not ground-truth campaigns."""),
    code("""cl = read_json("results/research_questions/clustering_answer.json")
print(json.dumps(cl, indent=2))"""),
    code("""profiles = pd.read_csv(RQ / "clustering_profiles_compact.csv")
display(profiles.round(3))
kchoice = pd.read_csv(TAB / "kmeans_k_choice.csv") if (TAB / "kmeans_k_choice.csv").exists() else pd.DataFrame()
if not kchoice.empty:
    display(kchoice.round(4))"""),
    code("show_fig('15_clusters_pca.png')"),
    md("""## Limitations\n\n- Not a safety guarantee: a low score is not proof that a site is legitimate.\n- PhiUSIIL's legitimate class is template-heavy; deep links can look unusual.\n- No live threat intelligence, DNS, certificate or blocklist checks.\n- Small URL edits can change the score; RQ3 quantifies this fragility.\n- The model is a second opinion alongside browser protection, MFA and organisational controls."""),
], "Research questions")

for name, notebook in notebooks.items():
    path = OUT / name
    nbf.write(notebook, path)
    print("wrote", path.relative_to(ROOT))
