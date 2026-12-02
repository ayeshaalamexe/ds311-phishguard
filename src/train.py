"""Model development, cross-validation, tuning and research-question experiments.

Protocol
--------
* Every fit uses training rows only.
* Model comparisons use a stratified 50,000-row training sample (documented)
  and stratified 5-fold CV.  SVM and the combined text model use smaller
  samples because their training cost grows quickly.
* The validation partition is used for model comparison and threshold choice.
* The test partition is never touched in this module.
"""
from __future__ import annotations

import json
import time
from typing import Callable

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    GradientBoostingClassifier, HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RandomizedSearchCV
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC, SVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from . import config as C
from .evaluate import (
    cross_validate, phishing_metrics, roc_pr_figure, save_json, threshold_table,
)
from .feature_selection import stratified_sample
from .preprocessing import add_string_features

plt.rcParams.update({"figure.dpi": 130, "savefig.dpi": 160, "savefig.bbox": "tight",
                     "axes.titleweight": "bold"})


# ---------------------------------------------------------------------------
# Model factories
# ---------------------------------------------------------------------------
def _scaled(model):
    return Pipeline([("scaler", StandardScaler()), ("model", model)])


def model_zoo() -> dict[str, Callable]:
    """Return fresh, unfitted estimators.  Factories avoid state leakage."""
    return {
        "Decision Tree": lambda: DecisionTreeClassifier(
            max_depth=14, min_samples_leaf=5, random_state=C.SEED),
        "Gaussian Naive Bayes": lambda: _scaled(GaussianNB()),
        "Logistic Regression": lambda: _scaled(LogisticRegression(
            max_iter=3000, C=1.0, n_jobs=-1, random_state=C.SEED)),
        "Random Forest": lambda: RandomForestClassifier(
            n_estimators=C.RF_TREES, min_samples_leaf=2, max_features="sqrt",
            n_jobs=-1, random_state=C.SEED),
        "Gradient Boosting": lambda: GradientBoostingClassifier(
            n_estimators=150, max_depth=3, learning_rate=0.08,
            subsample=0.9, random_state=C.SEED),
        "HistGradientBoosting": lambda: HistGradientBoostingClassifier(
            max_iter=300, learning_rate=0.08, max_leaf_nodes=31,
            min_samples_leaf=20, l2_regularization=1.0,
            early_stopping=True, validation_fraction=0.1,
            n_iter_no_change=20, random_state=C.SEED),
        "XGBoost": lambda: XGBClassifier(
            n_estimators=350, max_depth=6, learning_rate=0.08,
            subsample=0.9, colsample_bytree=0.9, tree_method="hist",
            n_jobs=-1, random_state=C.SEED, eval_metric="logloss"),
        "SVM (RBF)": lambda: _scaled(SVC(
            C=2.0, gamma="scale", kernel="rbf", probability=False,
            cache_size=1000, random_state=C.SEED)),
    }


def text_lr_factory(ngram=(3, 5), max_features=40000) -> Callable:
    def make():
        return Pipeline([
            ("tfidf", TfidfVectorizer(analyzer="char", ngram_range=ngram,
                                      max_features=max_features, min_df=3,
                                      sublinear_tf=True, lowercase=True)),
            ("clf", LogisticRegression(max_iter=2000, C=4.0, solver="liblinear",
                                       random_state=C.SEED)),
        ])
    return make


def text_svc_factory(ngram=(3, 6), max_features=40000) -> Callable:
    def make():
        return Pipeline([
            ("tfidf", TfidfVectorizer(analyzer="char", ngram_range=ngram,
                                      max_features=max_features, min_df=3,
                                      sublinear_tf=True, lowercase=True)),
            ("clf", LinearSVC(C=1.0, random_state=C.SEED)),
        ])
    return make


def combined_factory(features: list[str]) -> Callable:
    def make():
        pre = ColumnTransformer([
            ("num", StandardScaler(), features),
            ("txt", TfidfVectorizer(analyzer="char", ngram_range=(3, 5),
                                    max_features=25000, min_df=3,
                                    sublinear_tf=True), "URL"),
        ], remainder="drop")
        return Pipeline([
            ("pre", pre),
            ("clf", LogisticRegression(max_iter=1200, C=2.0, solver="liblinear",
                                       random_state=C.SEED)),
        ])
    return make


def _score(model, X, decision="proba"):
    if decision == "proba":
        return model.predict_proba(X)[:, 1]
    raw = model.decision_function(X)
    return 1.0 / (1.0 + np.exp(-np.asarray(raw)))


def evaluate_on_validation(factory, train_X, y_train, val_X, y_val,
                           decision="proba", threshold=0.5) -> dict:
    model = factory()
    t0 = time.perf_counter()
    model.fit(train_X, y_train)
    fit_s = time.perf_counter() - t0
    t1 = time.perf_counter()
    score = _score(model, val_X, decision)
    pred_s = time.perf_counter() - t1
    m = phishing_metrics(y_val, score, threshold)
    m["fit_seconds"] = fit_s
    m["predict_seconds"] = pred_s
    m["_score"] = score
    m["_model"] = model
    return m


# ---------------------------------------------------------------------------
# 1. Model zoo on the production URL-text feature set
# ---------------------------------------------------------------------------
def run_model_zoo(train, val, sample) -> pd.DataFrame:
    y = sample[C.TARGET]
    val_y = val[C.TARGET].to_numpy()
    rows = []
    zoo = model_zoo()
    for name, factory in zoo.items():
        if name == "SVM (RBF)":
            sub = stratified_sample(sample, C.SVM_SAMPLE)
            print(f"CV {name} (n={len(sub):,}) ...", flush=True)
            cv = cross_validate(factory, sub[C.STRING_FEATURES], sub[C.TARGET],
                                decision="decision")
            val_m = evaluate_on_validation(factory, sub[C.STRING_FEATURES], sub[C.TARGET],
                                           val[C.STRING_FEATURES], val_y, decision="decision")
        elif name == "Gradient Boosting":
            sub = stratified_sample(sample, C.GB_SAMPLE)
            print(f"CV {name} (n={len(sub):,}) ...", flush=True)
            cv = cross_validate(factory, sub[C.STRING_FEATURES], sub[C.TARGET])
            val_m = evaluate_on_validation(factory, sub[C.STRING_FEATURES], sub[C.TARGET],
                                           val[C.STRING_FEATURES], val_y)
        else:
            print(f"CV {name} (n={len(sample):,}) ...", flush=True)
            cv = cross_validate(factory, sample[C.STRING_FEATURES], y)
            val_m = evaluate_on_validation(factory, sample[C.STRING_FEATURES], y,
                                           val[C.STRING_FEATURES], val_y)
        rows.append({
            "model": name,
            "family": "tree" if "Tree" in name or "Forest" in name or "Boost" in name or name == "XGBoost" else "other",
            "train_rows_cv": len(sample) if name not in ("SVM (RBF)", "Gradient Boosting") else (C.SVM_SAMPLE if name == "SVM (RBF)" else C.GB_SAMPLE),
            "cv_roc_auc_mean": cv["cv_roc_auc_mean"], "cv_roc_auc_std": cv["cv_roc_auc_std"],
            "cv_pr_auc_mean": cv["cv_pr_auc_mean"],
            "cv_recall_mean": cv["cv_recall_mean"],
            "cv_precision_mean": cv["cv_precision_mean"],
            "cv_fit_seconds_mean": cv["fit_seconds_mean"],
            "val_roc_auc": val_m["roc_auc"], "val_pr_auc": val_m["pr_auc"],
            "val_accuracy": val_m["accuracy"], "val_precision": val_m["precision"],
            "val_recall": val_m["recall"], "val_f1": val_m["f1"],
            "val_missed_phish_per_1000": val_m["missed_phish_per_1000"],
            "val_false_alarms_per_1000": val_m["false_alarms_per_1000"],
            "val_predict_seconds": val_m["predict_seconds"],
        })

    # Text-only models
    for name, factory, n, decision in [
        ("Char TF-IDF (3,5) + LR", text_lr_factory((3, 5)), C.CV_SAMPLE, "proba"),
        ("Char TF-IDF (3,6) + Linear SVM", text_svc_factory((3, 6)), C.CV_SAMPLE, "decision"),
    ]:
        sub = stratified_sample(sample, n)
        print(f"CV {name} (n={len(sub):,}) ...", flush=True)
        cv = cross_validate(factory, sub["URL"], sub[C.TARGET], decision=decision)
        val_m = evaluate_on_validation(factory, sub["URL"], sub[C.TARGET], val["URL"], val_y,
                                       decision=decision)
        rows.append({
            "model": name, "family": "text", "train_rows_cv": len(sub),
            "cv_roc_auc_mean": cv["cv_roc_auc_mean"], "cv_roc_auc_std": cv["cv_roc_auc_std"],
            "cv_pr_auc_mean": cv["cv_pr_auc_mean"],
            "cv_recall_mean": cv["cv_recall_mean"],
            "cv_precision_mean": cv["cv_precision_mean"],
            "cv_fit_seconds_mean": cv["fit_seconds_mean"],
            "val_roc_auc": val_m["roc_auc"], "val_pr_auc": val_m["pr_auc"],
            "val_accuracy": val_m["accuracy"], "val_precision": val_m["precision"],
            "val_recall": val_m["recall"], "val_f1": val_m["f1"],
            "val_missed_phish_per_1000": val_m["missed_phish_per_1000"],
            "val_false_alarms_per_1000": val_m["false_alarms_per_1000"],
            "val_predict_seconds": val_m["predict_seconds"],
        })

    # Combined handcrafted + n-gram model
    sub = stratified_sample(sample, C.COMBINED_SAMPLE)
    print(f"CV Combined features + LR (n={len(sub):,}) ...", flush=True)
    combined_X = sub[["URL"] + C.STRING_FEATURES]
    combined_val = val[["URL"] + C.STRING_FEATURES]
    factory = combined_factory(C.STRING_FEATURES)
    cv = cross_validate(factory, combined_X, sub[C.TARGET])
    val_m = evaluate_on_validation(factory, combined_X, sub[C.TARGET], combined_val, val_y)
    rows.append({
        "model": "Handcrafted + char TF-IDF + LR", "family": "text+features",
        "train_rows_cv": len(sub),
        "cv_roc_auc_mean": cv["cv_roc_auc_mean"], "cv_roc_auc_std": cv["cv_roc_auc_std"],
        "cv_pr_auc_mean": cv["cv_pr_auc_mean"],
        "cv_recall_mean": cv["cv_recall_mean"],
        "cv_precision_mean": cv["cv_precision_mean"],
        "cv_fit_seconds_mean": cv["fit_seconds_mean"],
        "val_roc_auc": val_m["roc_auc"], "val_pr_auc": val_m["pr_auc"],
        "val_accuracy": val_m["accuracy"], "val_precision": val_m["precision"],
        "val_recall": val_m["recall"], "val_f1": val_m["f1"],
        "val_missed_phish_per_1000": val_m["missed_phish_per_1000"],
        "val_false_alarms_per_1000": val_m["false_alarms_per_1000"],
        "val_predict_seconds": val_m["predict_seconds"],
    })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 2. Feature configuration comparison (also RQ2 evidence)
# ---------------------------------------------------------------------------
CONFIGS = {
    "A. URL-only (official 19)": C.DATASET_URL_FEATURES,
    "A. URL-only (official 19, no HTTPS)": C.DATASET_URL_FEATURES_NO_HTTPS,
    "A. URL-only (production string 45)": C.STRING_FEATURES,
    "A. URL-only (production string 45, no HTTPS)": C.STRING_FEATURES_NO_HTTPS,
    "B. Page content + URL (43, leakage-controlled)": C.LEAKAGE_CONTROLLED_FEATURES,
    "B. Page content only (24)": C.PAGE_CONTENT_FEATURES,
    "C. Full 50 (includes suspected shortcuts)": C.FULL_FEATURES,
}


def _xgb_factory():
    return XGBClassifier(
        n_estimators=350, max_depth=6, learning_rate=0.08,
        subsample=0.9, colsample_bytree=0.9, tree_method="hist",
        n_jobs=-1, random_state=C.SEED, eval_metric="logloss")


def run_feature_configs(train, val, sample) -> pd.DataFrame:
    y = sample[C.TARGET]
    val_y = val[C.TARGET].to_numpy()
    rows = []
    for name, feats in CONFIGS.items():
        print(f"Config {name} ({len(feats)} features) ...", flush=True)
        cv = cross_validate(_xgb_factory, sample[feats], y)
        val_m = evaluate_on_validation(_xgb_factory, sample[feats], y, val[feats], val_y)
        rows.append({
            "configuration": name, "n_features": len(feats),
            "features": ", ".join(feats),
            "cv_roc_auc_mean": cv["cv_roc_auc_mean"], "cv_roc_auc_std": cv["cv_roc_auc_std"],
            "cv_pr_auc_mean": cv["cv_pr_auc_mean"],
            "cv_recall_mean": cv["cv_recall_mean"],
            "cv_precision_mean": cv["cv_precision_mean"],
            "val_roc_auc": val_m["roc_auc"], "val_pr_auc": val_m["pr_auc"],
            "val_accuracy": val_m["accuracy"], "val_precision": val_m["precision"],
            "val_recall": val_m["recall"], "val_f1": val_m["f1"],
            "val_missed_phish_per_1000": val_m["missed_phish_per_1000"],
            "val_false_alarms_per_1000": val_m["false_alarms_per_1000"],
            "fit_seconds": val_m["fit_seconds"],
            "_score": val_m["_score"],
        })
    table = pd.DataFrame(rows)
    return table


# ---------------------------------------------------------------------------
# 3. Hyperparameter tuning
# ---------------------------------------------------------------------------
def tune_xgb(sample) -> tuple[dict, pd.DataFrame]:
    print("Tuning XGBoost ...", flush=True)
    param_dist = {
        "n_estimators": [200, 300, 400, 500],
        "max_depth": [4, 5, 6, 7, 8],
        "learning_rate": [0.03, 0.05, 0.08, 0.12],
        "subsample": [0.8, 0.9, 1.0],
        "colsample_bytree": [0.7, 0.8, 0.9, 1.0],
        "min_child_weight": [1, 3, 5, 8],
        "gamma": [0, 0.1, 0.3],
        "reg_lambda": [1, 2, 5],
    }
    search = RandomizedSearchCV(
        XGBClassifier(tree_method="hist", n_jobs=-1, random_state=C.SEED,
                      eval_metric="logloss"),
        param_distributions=param_dist, n_iter=10, cv=3,
        scoring="average_precision", n_jobs=1, random_state=C.SEED,
        verbose=1, return_train_score=False,
    )
    search.fit(sample[C.STRING_FEATURES], sample[C.TARGET])
    res = pd.DataFrame(search.cv_results_).sort_values("rank_test_score")
    keep = ["rank_test_score", "mean_test_score", "std_test_score", "mean_fit_time",
            "params"]
    res[keep].to_csv(C.TABLES / "tuning_xgb.csv", index=False)
    return dict(search.best_params_), res


def tune_rf(sample) -> tuple[dict, pd.DataFrame]:
    print("Tuning Random Forest ...", flush=True)
    sub = stratified_sample(sample, 30000)
    param_dist = {
        "n_estimators": [200, 300, 400],
        "max_depth": [10, 16, 24, None],
        "min_samples_leaf": [1, 2, 4, 8],
        "max_features": ["sqrt", "log2", 0.4],
    }
    search = RandomizedSearchCV(
        RandomForestClassifier(n_jobs=-1, random_state=C.SEED),
        param_distributions=param_dist, n_iter=6, cv=3,
        scoring="average_precision", n_jobs=1, random_state=C.SEED,
        verbose=1, return_train_score=False,
    )
    search.fit(sub[C.STRING_FEATURES], sub[C.TARGET])
    res = pd.DataFrame(search.cv_results_).sort_values("rank_test_score")
    res[["rank_test_score", "mean_test_score", "std_test_score", "mean_fit_time",
         "params"]].to_csv(C.TABLES / "tuning_rf.csv", index=False)
    return dict(search.best_params_), res


# ---------------------------------------------------------------------------
# 4. Plots
# ---------------------------------------------------------------------------
def plot_model_comparison(table: pd.DataFrame) -> None:
    d = table.sort_values("val_pr_auc", ascending=True)
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    colors = plt.cm.Reds(np.linspace(0.35, 0.9, len(d)))
    axes[0].barh(d["model"], d["val_pr_auc"], color=colors)
    axes[0].set_xlabel("Validation PR-AUC (phishing)")
    axes[0].set_title("Model zoo: PR-AUC")
    axes[0].set_xlim(0, 1.02)
    axes[1].barh(d["model"], d["val_recall"], color=colors)
    axes[1].set_xlabel("Validation phishing recall at 0.50")
    axes[1].set_title("Model zoo: phishing recall")
    axes[1].set_xlim(0, 1.02)
    for ax in axes:
        ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(C.FIGURES / "12_model_zoo_comparison.png")
    plt.close(fig)


def plot_feature_configs(table: pd.DataFrame) -> None:
    d = table.sort_values("val_pr_auc", ascending=True)
    fig, ax = plt.subplots(figsize=(11, 5.5))
    y = np.arange(len(d))
    ax.barh(y - 0.18, d["val_roc_auc"], height=0.34, color="#2E86DE", label="ROC-AUC")
    ax.barh(y + 0.18, d["val_pr_auc"], height=0.34, color="#E50914", label="PR-AUC")
    ax.set_yticks(y); ax.set_yticklabels(d["configuration"], fontsize=8.5)
    ax.set_xlim(0.80, 1.005)
    ax.set_xlabel("Validation score (XGBoost, same split)")
    ax.set_title("Feature configuration comparison: URL-only vs page-content")
    ax.legend(frameon=False, loc="lower right")
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(C.FIGURES / "13_feature_configs.png")
    plt.close(fig)


def plot_threshold(table: pd.DataFrame, chosen: float, title: str, path) -> None:
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    ax.plot(table["threshold"], table["precision"], label="Precision", color="#2E86DE", linewidth=2)
    ax.plot(table["threshold"], table["recall"], label="Recall", color="#E50914", linewidth=2)
    ax.plot(table["threshold"], table["fbeta"], label="F2 (recall-weighted)", color="#16a34a", linewidth=2)
    ax.axvline(chosen, color="#111827", linestyle="--", linewidth=1.2,
               label=f"Chosen threshold = {chosen:.2f}")
    ax.set_xlabel("Decision threshold")
    ax.set_ylabel("Score")
    ax.set_title(title)
    ax.legend(frameon=False, fontsize=8)
    ax.grid(alpha=0.25)
    fig.savefig(path); plt.close(fig)


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------
def run(skip_zoo: bool = False) -> dict:
    train = add_string_features(pd.read_parquet(C.TRAIN_PARQUET))
    val = add_string_features(pd.read_parquet(C.VAL_PARQUET))
    sample = stratified_sample(train, C.CV_SAMPLE)
    print(f"Training rows: {len(train):,}; validation rows: {len(val):,}; "
          f"comparison sample: {len(sample):,}", flush=True)

    zoo_path = C.TABLES / "model_comparison.csv"
    if not skip_zoo or not zoo_path.exists():
        zoo = run_model_zoo(train, val, sample)
        zoo.drop(columns=[c for c in zoo.columns if c.startswith("_")]).to_csv(zoo_path, index=False)
        plot_model_comparison(zoo)
        save_json(zoo.to_dict(orient="records"), C.METRICS / "model_zoo.json")

    cfg = run_feature_configs(train, val, sample)
    cfg_public = cfg.drop(columns=[c for c in cfg.columns if c.startswith("_")])
    cfg_public.to_csv(C.TABLES / "feature_config_comparison.csv", index=False)
    plot_feature_configs(cfg)

    # RQ2 curves: URL-only XGB, page+URL XGB, full XGB
    curve_scores = {}
    for label, needle in [
        ("URL-only (production 45 features)", "production string 45)"),
        ("Page content + URL (43)", "Page content + URL (43"),
        ("Full 50 (shortcut leakage)", "Full 50"),
    ]:
        row = cfg[cfg["configuration"].str.contains(needle, regex=False)]
        if len(row):
            curve_scores[label] = row.iloc[0]["_score"]
    if len(curve_scores) >= 2:
        roc_pr_figure(val[C.TARGET].to_numpy(), curve_scores,
                      "RQ2: URL-only vs page-content vs full feature set",
                      C.FIGURES / "rq2_roc_pr.png")

    # Save RQ2 table
    rq2_rows = []
    for _, r in cfg.iterrows():
        group = "C. Full / leakage control" if r["configuration"].startswith("C.") else (
            "B. Page content" if r["configuration"].startswith("B.") else "A. URL-only")
        rq2_rows.append({
            "model_group": group, "configuration": r["configuration"],
            "n_features": r["n_features"],
            "roc_auc": r["val_roc_auc"], "pr_auc": r["val_pr_auc"],
            "accuracy": r["val_accuracy"], "precision": r["val_precision"],
            "recall": r["val_recall"], "f1": r["val_f1"],
            "missed_phish_per_1000": r["val_missed_phish_per_1000"],
            "false_alarms_per_1000": r["val_false_alarms_per_1000"],
            "fit_seconds": r["fit_seconds"],
        })
    rq2 = pd.DataFrame(rq2_rows)
    rq2.to_csv(C.RQ_DIR / "rq2_model_comparison.csv", index=False)

    xgb_params, xgb_res = tune_xgb(sample)
    rf_params, rf_res = tune_rf(sample)

    # Evaluate tuned models on validation
    tuned = {}
    for label, factory, params in [
        ("XGBoost tuned (string45)", _xgb_factory, xgb_params),
        ("Random Forest tuned (string45)",
         lambda: RandomForestClassifier(n_jobs=-1, random_state=C.SEED), rf_params),
    ]:
        model = factory()
        model.set_params(**params)
        model.fit(sample[C.STRING_FEATURES], sample[C.TARGET])
        score = model.predict_proba(val[C.STRING_FEATURES])[:, 1]
        m = phishing_metrics(val[C.TARGET], score, 0.5)
        m["model"] = label
        m["params"] = params
        tuned[label] = m
    save_json(tuned, C.METRICS / "tuned_models.json")

    answer = {
        "comparison_sample_size": len(sample),
        "model_comparison_csv": str(zoo_path.relative_to(C.ROOT)),
        "feature_config_csv": str((C.TABLES / "feature_config_comparison.csv").relative_to(C.ROOT)),
        "rq2_csv": str((C.RQ_DIR / "rq2_model_comparison.csv").relative_to(C.ROOT)),
        "xgb_best_params": xgb_params,
        "rf_best_params": rf_params,
        "tuned_validation": {k: {kk: vv for kk, vv in v.items() if not kk.startswith("_")}
                             for k, v in tuned.items()},
    }
    save_json(answer, C.METRICS / "model_development_summary.json")
    return answer


if __name__ == "__main__":
    run()
