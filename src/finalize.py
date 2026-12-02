"""Final model selection, one-shot test evaluation and artifact saving.

Selection happens on the validation partition.  The test partition is loaded
only after the model, ensemble weights and threshold have been frozen.
"""
from __future__ import annotations

import json
import platform
import time
from datetime import datetime, timezone

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
import xgboost as xgb
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_curve, precision_recall_curve, roc_auc_score, average_precision_score
from sklearn.pipeline import Pipeline

from . import config as C
from .evaluate import (
    bootstrap_metrics, calibration_figure, choose_threshold, confusion_figure,
    phishing_metrics, roc_pr_figure, save_json,
)
from .inference import PhishGuardPredictor
from .preprocessing import add_string_features

plt.rcParams.update({"figure.dpi": 130, "savefig.dpi": 160, "savefig.bbox": "tight",
                     "axes.titleweight": "bold"})
PHISH = "#E50914"
LEGIT = "#2E86DE"


def _xgb(params: dict | None = None):
    base = dict(n_estimators=350, max_depth=6, learning_rate=0.08,
                subsample=0.9, colsample_bytree=0.9, tree_method="hist",
                n_jobs=-1, random_state=C.SEED, eval_metric="logloss")
    if params:
        base.update(params)
    return xgb.XGBClassifier(**base)


def _tfidf():
    return Pipeline([
        ("tfidf", TfidfVectorizer(analyzer="char", ngram_range=(3, 5),
                                  max_features=40000, min_df=3,
                                  sublinear_tf=True, lowercase=True)),
        ("clf", LogisticRegression(max_iter=2000, C=4.0, solver="liblinear",
                                   random_state=C.SEED)),
    ])


def _load_tuned_params() -> dict:
    path = C.METRICS / "model_development_summary.json"
    if path.exists():
        d = json.loads(path.read_text(encoding="utf-8"))
        return d.get("xgb_best_params", {})
    return {}


def _val_metrics(prob, y):
    m = phishing_metrics(y, prob, 0.5)
    return m


def run() -> dict:
    train = add_string_features(pd.read_parquet(C.TRAIN_PARQUET))
    val = add_string_features(pd.read_parquet(C.VAL_PARQUET))
    print(f"Train {len(train):,} | Val {len(val):,}", flush=True)
    y_val = val[C.TARGET].to_numpy()
    feats = C.STRING_FEATURES
    tuned = _load_tuned_params()

    candidates = {}
    t0 = time.perf_counter()
    print("Fitting XGBoost on training partition ...", flush=True)
    xgb_model = _xgb(tuned)
    xgb_model.fit(train[feats], train[C.TARGET])
    xgb_val = xgb_model.predict_proba(val[feats])[:, 1]
    candidates["XGBoost (tuned, URL-text features)"] = {
        "kind": "xgb", "val_prob": xgb_val, "model": xgb_model,
        "fit_seconds": time.perf_counter() - t0,
    }

    print("Fitting character TF-IDF + Logistic Regression ...", flush=True)
    t0 = time.perf_counter()
    text_model = _tfidf()
    text_model.fit(train["URL"], train[C.TARGET])
    text_val = text_model.predict_proba(val["URL"])[:, 1]
    candidates["Char TF-IDF (3,5) + LR"] = {
        "kind": "tfidf", "val_prob": text_val, "model": text_model,
        "fit_seconds": time.perf_counter() - t0,
    }

    # Tune the ensemble weight on validation only.
    best_w, best_score = 0.5, -1.0
    for w in np.arange(0.0, 1.01, 0.05):
        p = w * xgb_val + (1 - w) * text_val
        ap = average_precision_score(y_val, p)
        if ap > best_score:
            best_w, best_score = float(w), float(ap)
    ens_val = best_w * xgb_val + (1 - best_w) * text_val
    candidates["Ensemble (XGB + char TF-IDF)"] = {
        "kind": "ensemble", "val_prob": ens_val, "model": None,
        "xgb_weight": best_w, "fit_seconds": 0.0,
    }

    rows = []
    for name, c in candidates.items():
        m = _val_metrics(c["val_prob"], y_val)
        m["model"] = name
        m["fit_seconds"] = c["fit_seconds"]
        m["xgb_weight"] = c.get("xgb_weight", 1.0 if c["kind"] == "xgb" else 0.0)
        rows.append(m)
    comp = pd.DataFrame(rows).sort_values(["pr_auc", "recall"], ascending=False)
    comp_keep = ["model", "roc_auc", "pr_auc", "accuracy", "precision", "recall", "f1",
                 "missed_phish_per_1000", "false_alarms_per_1000", "fit_seconds",
                 "xgb_weight"]
    comp[comp_keep].to_csv(C.TABLES / "final_candidate_comparison.csv", index=False)

    # Selection rule: highest validation PR-AUC; recall breaks ties.
    best = comp.iloc[0]
    best_name = str(best["model"])
    print(f"Selected model on validation: {best_name}", flush=True)

    # Threshold on validation with F2, recall-weighted.
    threshold, th_table = choose_threshold(y_val, candidates[best_name]["val_prob"])
    th_table.to_csv(C.METRICS / "final_threshold_table.csv", index=False)
    fig, ax = plt.subplots(figsize=(7.8, 4.6))
    ax.plot(th_table["threshold"], th_table["precision"], label="Precision", color=LEGIT, linewidth=2)
    ax.plot(th_table["threshold"], th_table["recall"], label="Recall", color=PHISH, linewidth=2)
    ax.plot(th_table["threshold"], th_table["fbeta"], label="F2 (recall-weighted)", color="#16a34a", linewidth=2)
    ax.axvline(threshold, color="#111827", ls="--", linewidth=1.2,
               label=f"Chosen = {threshold:.2f}")
    ax.set_xlabel("Decision threshold")
    ax.set_ylabel("Score")
    ax.set_title("Final threshold selected on validation (F2)")
    ax.legend(frameon=False, fontsize=8)
    ax.grid(alpha=0.25)
    fig.savefig(C.FIGURES / "16_final_threshold.png")
    plt.close(fig)
    save_json({"threshold": threshold, "policy": "maximise F2 (beta=2) on validation",
               "validation_metrics_at_threshold": phishing_metrics(y_val, candidates[best_name]["val_prob"], threshold),
               "table": str((C.METRICS / "final_threshold_table.csv").relative_to(C.ROOT))},
              C.THRESHOLD_JSON)

    # ------------------------------------------------------------------
    # Freeze the choice, refit on train + validation, then open the test set.
    # ------------------------------------------------------------------
    trainval = pd.concat([train, val], ignore_index=True)
    print(f"Refitting {best_name} on train+val ({len(trainval):,}) ...", flush=True)
    t0 = time.perf_counter()
    if best_name.startswith("XGBoost"):
        final_xgb = _xgb(tuned)
        final_xgb.fit(trainval[feats], trainval[C.TARGET])
        final_text = None
        weight_xgb = 1.0
    elif best_name.startswith("Char TF-IDF"):
        final_xgb = None
        final_text = _tfidf()
        final_text.fit(trainval["URL"], trainval[C.TARGET])
        weight_xgb = 0.0
    else:
        final_xgb = _xgb(tuned)
        final_xgb.fit(trainval[feats], trainval[C.TARGET])
        final_text = _tfidf()
        final_text.fit(trainval["URL"], trainval[C.TARGET])
        weight_xgb = float(candidates[best_name]["xgb_weight"])
    refit_seconds = time.perf_counter() - t0

    test = add_string_features(pd.read_parquet(C.TEST_PARQUET))
    y_test = test[C.TARGET].to_numpy()
    print(f"One-shot test evaluation on {len(test):,} rows ...", flush=True)
    xgb_test = final_xgb.predict_proba(test[feats])[:, 1] if final_xgb is not None else None
    text_test = final_text.predict_proba(test["URL"])[:, 1] if final_text is not None else None
    if final_xgb is not None and final_text is not None:
        test_prob = weight_xgb * xgb_test + (1 - weight_xgb) * text_test
    elif final_xgb is not None:
        test_prob = xgb_test
    else:
        test_prob = text_test
    test_metrics = phishing_metrics(y_test, test_prob, threshold)
    test_metrics.update({
        "model": best_name,
        "threshold": threshold,
        "test_rows": int(len(test)),
        "refit_seconds": refit_seconds,
    })
    ci = bootstrap_metrics(y_test, test_prob, threshold, n_boot=500)
    test_metrics["bootstrap_95ci"] = ci
    save_json(test_metrics, C.METRICS / "final_test_metrics.json")

    confusion_figure(y_test, test_prob, threshold, f"Final test confusion matrix: {best_name}",
                     C.FIGURES / "17_final_confusion_matrix.png")
    scores = {best_name: test_prob}
    if xgb_test is not None and text_test is not None:
        scores["XGBoost only"] = xgb_test
        scores["Char TF-IDF only"] = text_test
    roc_pr_figure(y_test, scores, "Final one-shot test evaluation", C.FIGURES / "18_final_roc_pr.png")
    brier, ece = calibration_figure(y_test, test_prob, "Final model calibration (test set)",
                                    C.FIGURES / "19_final_calibration.png")

    # Persist test predictions for transparency / dashboard.
    pred_df = pd.DataFrame({
        "URL": test["URL"].to_numpy(),
        "label": test["label"].to_numpy(),
        "is_phishing": y_test,
        "probability": test_prob,
        "prediction": (test_prob >= threshold).astype(int),
    })
    pred_df.to_parquet(C.METRICS / "final_test_predictions.parquet", index=False)

    # ------------------------------------------------------------------
    # Save artifacts
    # ------------------------------------------------------------------
    models = []
    if final_xgb is not None:
        models.append({"name": "XGBoost (URL-text features)", "type": "xgb",
                       "model": final_xgb, "weight": weight_xgb})
    if final_text is not None:
        models.append({"name": "Character TF-IDF + LR", "type": "tfidf",
                       "model": final_text, "weight": 1.0 - weight_xgb})
    legit_train = trainval[trainval[C.TARGET] == 0]
    baseline = {f: float(legit_train[f].median()) for f in feats}
    bundle = {
        "version": "1.0.0",
        "models": models,
        "features": feats,
        "threshold": threshold,
        "threshold_policy": "maximise F2 (beta=2) on validation predictions",
        "baseline": baseline,
        "metadata": {
            "selected_model": best_name,
            "xgb_weight": weight_xgb,
            "trained_on": "train+validation",
            "train_rows": int(len(trainval)),
            "test_rows": int(len(test)),
        },
    }
    joblib.dump(bundle, C.FINAL_MODEL)
    save_json(baseline, C.EXPLAIN_BASELINE)
    save_json({
        "production_feature_set": "STRING_FEATURES (45 URL-string features)",
        "features": feats,
        "no_https_features": C.STRING_FEATURES_NO_HTTPS,
        "dataset_url_features_19": C.DATASET_URL_FEATURES,
        "leakage_controlled_43": C.LEAKAGE_CONTROLLED_FEATURES,
        "full_50": C.FULL_FEATURES,
        "leakage_suspects_removed": C.LEAKAGE_SUSPECTS,
        "page_content_features": C.PAGE_CONTENT_FEATURES,
    }, C.FEATURE_CONFIG)

    metadata = {
        "project": "PhishGuard - Phishing URL Miner",
        "course": "DS-311 Data Mining, BS Artificial Intelligence, NUST",
        "group": "Group 4: Ayesha Alam, Sara Ilyas, Muhammad Hassaan Adil",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "selected_model": best_name,
        "selection_rule": "highest validation PR-AUC, recall breaks ties",
        "ensemble_xgb_weight": weight_xgb,
        "threshold": threshold,
        "threshold_policy": "F2 on validation",
        "features": feats,
        "n_features": len(feats),
        "data": {
            "source": "PhiUSIIL Phishing URL Dataset, UCI ID 967, CC BY 4.0",
            "raw_rows": 235795,
            "clean_rows": 235370,
            "train_rows": int(len(train)),
            "val_rows": int(len(val)),
            "test_rows": int(len(test)),
            "seed": C.SEED,
        },
        "validation": {k: v for k, v in best.items() if k in (
            "roc_auc", "pr_auc", "accuracy", "precision", "recall", "f1",
            "missed_phish_per_1000", "false_alarms_per_1000")},
        "test": {k: v for k, v in test_metrics.items() if k not in ("bootstrap_95ci",)},
        "bootstrap_95ci": ci,
        "calibration": {"brier": brier, "mean_abs_calibration_error": ece},
        "runtime_seconds": {"refit_trainval": refit_seconds},
        "environment": {
            "python": platform.python_version(),
            "scikit_learn": sklearn.__version__,
            "xgboost": xgb.__version__,
            "pandas": pd.__version__,
            "numpy": np.__version__,
        },
        "safety": "URLs are analysed as strings only; the app never makes network requests.",
        "artifacts": {
            "bundle": str(C.FINAL_MODEL.relative_to(C.ROOT)),
            "threshold": str(C.THRESHOLD_JSON.relative_to(C.ROOT)),
            "feature_config": str(C.FEATURE_CONFIG.relative_to(C.ROOT)),
        },
    }
    save_json(metadata, C.MODEL_METADATA)

    # RQ2 final confirmatory row for the production model (test is now open).
    prod = {
        "model": best_name,
        "evaluation_set": "test (one-shot)",
        "roc_auc": test_metrics["roc_auc"], "pr_auc": test_metrics["pr_auc"],
        "precision": test_metrics["precision"], "recall": test_metrics["recall"],
        "f1": test_metrics["f1"], "threshold": threshold,
        "missed_phish_per_1000": test_metrics["missed_phish_per_1000"],
        "false_alarms_per_1000": test_metrics["false_alarms_per_1000"],
    }
    save_json(prod, C.RQ_DIR / "rq2_production_test.json")
    print(json.dumps({"selected_model": best_name, "threshold": threshold,
                      "test": {k: test_metrics[k] for k in ("roc_auc", "pr_auc", "precision", "recall", "f1")}},
                     indent=2))
    return metadata


if __name__ == "__main__":
    run()
