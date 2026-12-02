"""Evaluation helpers shared by every experiment.

All functions take the phishing class as the positive class (``is_phishing=1``).
"""
from __future__ import annotations

import json
import time
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    accuracy_score, auc, average_precision_score, brier_score_loss,
    confusion_matrix, f1_score, precision_recall_curve, precision_score,
    recall_score, roc_auc_score, roc_curve,
)
from sklearn.model_selection import StratifiedKFold

from . import config as C

PHISH = "#E50914"
LEGIT = "#2E86DE"


def phishing_metrics(y_true, y_score, threshold: float = 0.5) -> dict[str, Any]:
    y_true = np.asarray(y_true).astype(int)
    y_score = np.asarray(y_score, dtype=float)
    y_pred = (y_score >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    n = len(y_true)
    n_phish = int((y_true == 1).sum())
    n_legit = int((y_true == 0).sum())
    roc = float(roc_auc_score(y_true, y_score)) if len(np.unique(y_true)) > 1 else float("nan")
    pr = float(average_precision_score(y_true, y_score)) if n_phish else float("nan")
    return {
        "n": int(n),
        "n_phishing": n_phish,
        "n_legitimate": n_legit,
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": roc,
        "pr_auc": pr,
        "brier": float(brier_score_loss(y_true, y_score)),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
        "false_positive_rate": float(fp / n_legit) if n_legit else float("nan"),
        "false_negative_rate": float(fn / n_phish) if n_phish else float("nan"),
        "missed_phish_per_1000": float(1000 * fn / n_phish) if n_phish else float("nan"),
        "false_alarms_per_1000": float(1000 * fp / n_legit) if n_legit else float("nan"),
    }


def threshold_table(y_true, y_score, beta: float = C.BETA_FOR_THRESHOLD) -> pd.DataFrame:
    rows = []
    for t in np.round(np.arange(0.05, 0.951, 0.01), 2):
        m = phishing_metrics(y_true, y_score, float(t))
        p, r = m["precision"], m["recall"]
        fbeta = (1 + beta ** 2) * p * r / (beta ** 2 * p + r) if (p + r) else 0.0
        rows.append({"threshold": float(t), "precision": p, "recall": r,
                     "f1": m["f1"], "fbeta": float(fbeta),
                     "false_alarms_per_1000": m["false_alarms_per_1000"],
                     "missed_phish_per_1000": m["missed_phish_per_1000"]})
    return pd.DataFrame(rows)


def choose_threshold(y_true, y_score, beta: float = C.BETA_FOR_THRESHOLD) -> tuple[float, pd.DataFrame]:
    table = threshold_table(y_true, y_score, beta)
    best = table.sort_values(["fbeta", "recall", "precision"], ascending=False).iloc[0]
    return float(best["threshold"]), table


def bootstrap_metrics(y_true, y_score, threshold: float, n_boot: int = 500,
                      seed: int = C.SEED) -> dict[str, dict[str, float]]:
    rng = np.random.default_rng(seed)
    y_true = np.asarray(y_true).astype(int)
    y_score = np.asarray(y_score, dtype=float)
    n = len(y_true)
    keys = ["accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc"]
    vals: dict[str, list[float]] = {k: [] for k in keys}
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        if len(np.unique(y_true[idx])) < 2:
            continue
        m = phishing_metrics(y_true[idx], y_score[idx], threshold)
        for k in keys:
            vals[k].append(m[k])
    out = {}
    point = phishing_metrics(y_true, y_score, threshold)
    for k in keys:
        arr = np.asarray(vals[k], dtype=float)
        arr = arr[np.isfinite(arr)]
        out[k] = {
            "point": point[k],
            "ci_low": float(np.percentile(arr, 2.5)),
            "ci_high": float(np.percentile(arr, 97.5)),
        }
    return out


def confusion_figure(y_true, y_score, threshold, title, path):
    cm = confusion_matrix(y_true, (np.asarray(y_score) >= threshold).astype(int), labels=[0, 1])
    fig, ax = plt.subplots(figsize=(5.4, 4.5))
    im = ax.imshow(cm, cmap="Reds")
    ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
    ax.set_xticklabels(["Legitimate", "Phishing"])
    ax.set_yticklabels(["Legitimate", "Phishing"])
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
    ax.set_title(title)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() * 0.5 else "#111827",
                    fontsize=14, fontweight="bold")
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.savefig(path); plt.close(fig)


def roc_pr_figure(y_true, scores: dict[str, np.ndarray], title: str, path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5))
    for name, score in scores.items():
        fpr, tpr, _ = roc_curve(y_true, score)
        axes[0].plot(fpr, tpr, linewidth=2, label=f"{name} (AUC {roc_auc_score(y_true, score):.4f})")
        prec, rec, _ = precision_recall_curve(y_true, score)
        axes[1].plot(rec, prec, linewidth=2,
                     label=f"{name} (AP {average_precision_score(y_true, score):.4f})")
    axes[0].plot([0, 1], [0, 1], "--", color="#9ca3af", linewidth=1)
    axes[0].set_xlabel("False-positive rate"); axes[0].set_ylabel("True-positive rate")
    axes[0].set_title("ROC curves"); axes[0].legend(fontsize=8, frameon=False, loc="lower right")
    axes[1].set_xlabel("Phishing recall"); axes[1].set_ylabel("Phishing precision")
    axes[1].set_title("Precision-recall curves"); axes[1].legend(fontsize=8, frameon=False, loc="lower left")
    fig.suptitle(title, fontsize=13, fontweight="bold")
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def calibration_figure(y_true, y_score, title: str, path) -> tuple[float, float]:
    frac, mean = calibration_curve(y_true, y_score, n_bins=12, strategy="quantile")
    brier = brier_score_loss(y_true, y_score)
    fig, ax = plt.subplots(figsize=(6, 4.6))
    ax.plot([0, 1], [0, 1], "--", color="#9ca3af", label="Perfect calibration")
    ax.plot(mean, frac, marker="o", color=PHISH, linewidth=2, label=f"Model (Brier {brier:.4f})")
    ax.fill_between(mean, frac, mean, alpha=0.12, color=PHISH)
    ax.set_xlabel("Mean predicted probability of phishing")
    ax.set_ylabel("Observed phishing fraction")
    ax.set_title(title)
    ax.legend(frameon=False)
    ax.text(0.02, 0.95, "Above the diagonal = under-confident\nBelow = over-confident",
            transform=ax.transAxes, fontsize=8, va="top", color="#4b5563")
    fig.savefig(path); plt.close(fig)
    return float(brier), float(np.mean(np.abs(frac - mean)))


def save_json(obj: Any, path) -> None:
    def default(o):
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, (np.bool_,)):
            return bool(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        return str(o)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2, default=default)


def cross_validate(model_factory, X, y, n_folds: int = C.N_FOLDS,
                   seed: int = C.SEED, decision: str = "proba") -> dict:
    """Stratified CV returning pooled out-of-fold predictions and timings."""
    X = np.asarray(X) if not isinstance(X, pd.DataFrame) else X.reset_index(drop=True)
    y = np.asarray(y)
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    oof = np.zeros(len(y), dtype=float)
    fold_rows = []
    for k, (tr, te) in enumerate(skf.split(X, y), 1):
        model = model_factory()
        t0 = time.perf_counter()
        model.fit(X.iloc[tr] if isinstance(X, pd.DataFrame) else X[tr], y[tr])
        fit_time = time.perf_counter() - t0
        t1 = time.perf_counter()
        if decision == "proba":
            score = model.predict_proba(X.iloc[te] if isinstance(X, pd.DataFrame) else X[te])[:, 1]
        else:
            raw = model.decision_function(X.iloc[te] if isinstance(X, pd.DataFrame) else X[te])
            score = 1 / (1 + np.exp(-np.asarray(raw)))
        pred_time = time.perf_counter() - t1
        oof[te] = score
        fold_rows.append({"fold": k, "fit_seconds": fit_time,
                          "predict_seconds": pred_time,
                          "roc_auc": float(roc_auc_score(y[te], score)),
                          "pr_auc": float(average_precision_score(y[te], score)),
                          "recall": float(recall_score(y[te], score >= 0.5, zero_division=0)),
                          "precision": float(precision_score(y[te], score >= 0.5, zero_division=0))})
    pooled = phishing_metrics(y, oof, 0.5)
    pooled["cv_folds"] = fold_rows
    pooled["cv_roc_auc_mean"] = float(np.mean([r["roc_auc"] for r in fold_rows]))
    pooled["cv_roc_auc_std"] = float(np.std([r["roc_auc"] for r in fold_rows]))
    pooled["cv_pr_auc_mean"] = float(np.mean([r["pr_auc"] for r in fold_rows]))
    pooled["cv_precision_mean"] = float(np.mean([r["precision"] for r in fold_rows]))
    pooled["cv_recall_mean"] = float(np.mean([r["recall"] for r in fold_rows]))
    pooled["fit_seconds_mean"] = float(np.mean([r["fit_seconds"] for r in fold_rows]))
    pooled["predict_seconds_mean"] = float(np.mean([r["predict_seconds"] for r in fold_rows]))
    pooled["oof"] = oof
    return pooled
