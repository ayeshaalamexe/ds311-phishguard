"""Feature ranking (MI, chi-square, random forest) and RQ1 feature-count study."""
from __future__ import annotations

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import chi2, mutual_info_classif
from xgboost import XGBClassifier

from . import config as C
from .evaluate import cross_validate, phishing_metrics, save_json
from .preprocessing import add_string_features

plt.rcParams.update({"figure.dpi": 130, "savefig.dpi": 160, "savefig.bbox": "tight",
                     "axes.titleweight": "bold"})


def stratified_sample(df: pd.DataFrame, n: int, seed: int = C.SEED) -> pd.DataFrame:
    if n >= len(df):
        return df.copy()
    parts = []
    for cls, grp in df.groupby(C.TARGET):
        take = max(1, int(round(n * len(grp) / len(df))))
        parts.append(grp.sample(min(take, len(grp)), random_state=seed))
    out = pd.concat(parts)
    # correct rounding so the sample is exactly n
    if len(out) > n:
        out = out.sample(n, random_state=seed)
    elif len(out) < n:
        extra = df.drop(out.index).sample(n - len(out), random_state=seed)
        out = pd.concat([out, extra])
    return out.sample(frac=1.0, random_state=seed).reset_index(drop=True)


def rank_features(X: pd.DataFrame, y: pd.Series, rf_sample: int = 30000,
                  seed: int = C.SEED) -> pd.DataFrame:
    """Return MI, chi-square, RF importance and an average-rank consensus.

    All three selectors are fitted on the supplied training rows only.
    """
    X = X.reset_index(drop=True)
    y = np.asarray(y).astype(int)
    if len(X) > rf_sample:
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(X), rf_sample, replace=False)
        Xs, ys = X.iloc[idx], y[idx]
    else:
        Xs, ys = X, y

    mi = mutual_info_classif(Xs, ys, discrete_features=False, random_state=seed)
    chi_scores, chi_p = chi2(Xs, ys)
    rf = RandomForestClassifier(
        n_estimators=250, max_depth=14, min_samples_leaf=2,
        n_jobs=-1, random_state=seed, class_weight=None,
    )
    rf.fit(Xs, ys)
    imp = rf.feature_importances_

    out = pd.DataFrame({
        "feature": X.columns,
        "mutual_information": mi,
        "chi2": chi_scores,
        "chi2_p_value": chi_p,
        "rf_importance": imp,
    })
    for col in ("mutual_information", "chi2", "rf_importance"):
        out[f"{col}_rank"] = out[col].rank(ascending=False, method="average")
    out["average_rank"] = out[[f"{c}_rank" for c in
                               ("mutual_information", "chi2", "rf_importance")]].mean(axis=1)
    out = out.sort_values("average_rank").reset_index(drop=True)
    out["consensus_rank"] = np.arange(1, len(out) + 1)
    for col in ("mutual_information", "chi2", "rf_importance"):
        mx = out[col].max()
        out[f"{col}_norm"] = out[col] / mx if mx else 0.0
    return out


def _plot_ranking(rank: pd.DataFrame, title: str, path, n: int = 20) -> None:
    d = rank.head(n).iloc[::-1]
    fig, ax = plt.subplots(figsize=(9.5, max(5, 0.32 * n + 1.5)))
    colors = plt.cm.Reds(np.linspace(0.35, 0.9, len(d)))
    ax.barh(d["feature"], d["rf_importance_norm"], color=colors)
    ax.set_xlabel("Random-forest importance (normalised)")
    ax.set_title(title)
    ax.grid(axis="x", alpha=0.25)
    for i, (_, r) in enumerate(d.iterrows()):
        ax.text(r["rf_importance_norm"] + 0.008, i, f"rank {int(r['consensus_rank'])}",
                va="center", fontsize=7.5, color="#374151")
    fig.savefig(path); plt.close(fig)


def _xgb_factory(n_estimators: int = 250, max_depth: int = 6, lr: float = 0.08):
    def make():
        return XGBClassifier(
            n_estimators=n_estimators, max_depth=max_depth, learning_rate=lr,
            subsample=0.9, colsample_bytree=0.9, tree_method="hist",
            n_jobs=-1, random_state=C.SEED, eval_metric="logloss",
        )
    return make


def run() -> dict:
    train = pd.read_parquet(C.TRAIN_PARQUET)
    val = pd.read_parquet(C.VAL_PARQUET)
    train = add_string_features(train)
    val = add_string_features(val)

    sample = stratified_sample(train, C.CV_SAMPLE)
    y = sample[C.TARGET]
    sample[["URL", C.TARGET]].to_csv(C.METRICS / "feature_selection_sample.csv", index=False)

    configs = {
        "string45": C.STRING_FEATURES,
        "dataset_url19": C.DATASET_URL_FEATURES,
        "leakage_controlled43": C.LEAKAGE_CONTROLLED_FEATURES,
        "full50": C.FULL_FEATURES,
    }
    rankings = {}
    for name, feats in configs.items():
        print(f"Ranking {name} ({len(feats)} features) ...", flush=True)
        rank = rank_features(sample[feats], y)
        rank.to_csv(C.TABLES / f"feature_ranking_{name}.csv", index=False)
        rankings[name] = rank
        _plot_ranking(rank, f"Feature importance ranking - {name}", C.FIGURES / f"feature_ranking_{name}.png")

    # ------------------------------------------------------------------
    # RQ1: how many URL-string features are enough?
    # ------------------------------------------------------------------
    rank = rankings["string45"]
    feature_order = rank["feature"].tolist()
    counts = [5, 10, 15, 20, 30, len(feature_order)]
    val_y = val[C.TARGET].to_numpy()
    cv_sample = stratified_sample(train, min(40000, C.CV_SAMPLE))
    rows = []
    for k in counts:
        feats = feature_order[:k]
        print(f"RQ1: training XGBoost with top {k} features ...", flush=True)
        cv = cross_validate(_xgb_factory(), cv_sample[feats], cv_sample[C.TARGET],
                            n_folds=C.N_FOLDS, decision="proba")
        model = _xgb_factory()()
        model.fit(sample[feats], y)
        prob = model.predict_proba(val[feats])[:, 1]
        m = phishing_metrics(val_y, prob, 0.5)
        rows.append({
            "n_features": k,
            "cv_roc_auc_mean": cv["cv_roc_auc_mean"],
            "cv_roc_auc_std": cv["cv_roc_auc_std"],
            "cv_pr_auc_mean": cv["cv_pr_auc_mean"],
            "cv_recall_mean": cv["cv_recall_mean"],
            "cv_precision_mean": cv["cv_precision_mean"],
            "val_roc_auc": m["roc_auc"],
            "val_pr_auc": m["pr_auc"],
            "val_precision": m["precision"],
            "val_recall": m["recall"],
            "val_f1": m["f1"],
            "val_false_alarms_per_1000": m["false_alarms_per_1000"],
            "val_missed_phish_per_1000": m["missed_phish_per_1000"],
            "fit_seconds_mean": cv["fit_seconds_mean"],
            "features": ", ".join(feats),
        })
    table = pd.DataFrame(rows)
    table.to_csv(C.RQ_DIR / "rq1_feature_count.csv", index=False)

    # performance vs feature count
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    axes[0].errorbar(table["n_features"], table["cv_roc_auc_mean"],
                     yerr=table["cv_roc_auc_std"], marker="o", capsize=3,
                     color="#E50914", linewidth=2, label="5-fold CV ROC-AUC")
    axes[0].plot(table["n_features"], table["val_roc_auc"], marker="s",
                 color="#2E86DE", linewidth=2, label="Validation ROC-AUC")
    axes[0].set_xlabel("Number of URL-text features")
    axes[0].set_ylabel("ROC-AUC")
    axes[0].set_title("RQ1: performance vs feature count")
    axes[0].legend(frameon=False)
    axes[1].plot(table["n_features"], table["val_recall"], marker="o", color="#E50914",
                 linewidth=2, label="Phishing recall")
    axes[1].plot(table["n_features"], table["val_precision"], marker="s", color="#2E86DE",
                 linewidth=2, label="Phishing precision")
    axes[1].plot(table["n_features"], table["val_f1"], marker="^", color="#16a34a",
                 linewidth=2, label="F1")
    axes[1].set_xlabel("Number of URL-text features")
    axes[1].set_ylabel("Score at threshold 0.50")
    axes[1].set_title("RQ1: precision, recall and F1")
    axes[1].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(C.FIGURES / "rq1_performance_vs_feature_count.png")
    plt.close(fig)

    _plot_ranking(rank, "RQ1: top 20 URL-text features (consensus ranking)",
                  C.FIGURES / "rq1_feature_importance.png", n=20)
    rank.to_csv(C.RQ_DIR / "rq1_feature_ranking.csv", index=False)

    # Choose the smallest k whose validation ROC-AUC is within 0.002 of the best
    # and whose validation recall is within 1 percentage point of the best.
    best_auc = table["val_roc_auc"].max()
    best_rec = table["val_recall"].max()
    eligible = table[(table["val_roc_auc"] >= best_auc - 0.002) &
                     (table["val_recall"] >= best_rec - 0.01)]
    minimal = int(eligible["n_features"].min())
    answer = {
        "all_features": len(feature_order),
        "counts_tested": counts,
        "best_validation_roc_auc": float(best_auc),
        "best_validation_recall": float(best_rec),
        "minimal_subset_size": minimal,
        "minimal_subset_features": feature_order[:minimal],
        "top_10_features": feature_order[:10],
        "top_5_features": feature_order[:5],
    }
    save_json(answer, C.RQ_DIR / "rq1_answer.json")
    save_json({name: r.to_dict(orient="records") for name, r in rankings.items()},
              C.RQ_DIR / "feature_rankings.json")
    print("RQ1 complete:", answer["minimal_subset_size"], "features")
    return answer


if __name__ == "__main__":
    run()
