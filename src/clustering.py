"""K-means clustering of phishing URLs (descriptive, not ground-truth classes)."""
from __future__ import annotations

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from . import config as C
from .evaluate import save_json

plt.rcParams.update({"figure.dpi": 130, "savefig.dpi": 160, "savefig.bbox": "tight",
                     "axes.titleweight": "bold"})


def _top_tlds(series: pd.Series, n: int = 5) -> str:
    return ", ".join(series.value_counts().head(n).index.astype(str))


def _name_cluster(row: pd.Series) -> str:
    def get(name: str, default: float) -> float:
        for key in (name, f"{name}_mean"):
            if key in row and pd.notna(row[key]):
                return float(row[key])
        return default

    https = get("IsHTTPS", 0.0)
    length = get("URLLength", 0.0)
    query = get("NoOfQMarkInURL", 0.0) + get("NoOfAmpersandInURL", 0.0)
    if length >= 90 or query >= 3:
        return "Long, parameter-heavy URLs"
    if https >= 0.75 and length >= 38:
        return "Medium-length HTTPS URLs"
    if https < 0.35:
        return "Short, mostly plain-HTTP URLs"
    return "Mixed short/medium HTTPS URLs"


def run(sample_for_k: int = 40000, seed: int = C.SEED) -> dict:
    train = pd.read_parquet(C.TRAIN_PARQUET)
    all_df = pd.concat([pd.read_parquet(p) for p in
                        (C.TRAIN_PARQUET, C.VAL_PARQUET, C.TEST_PARQUET)],
                       ignore_index=True)
    train_phish = train[train[C.TARGET] == 1]
    all_phish = all_df[all_df[C.TARGET] == 1].copy()
    feats = C.DATASET_URL_FEATURES

    # Scaler fitted on training phishing rows only, then applied to all phishing.
    scaler = StandardScaler().fit(train_phish[feats])
    X_train = np.clip(scaler.transform(train_phish[feats]), -3, 3)
    X_all = np.clip(scaler.transform(all_phish[feats]), -3, 3)

    rng = np.random.default_rng(seed)
    if len(X_train) > sample_for_k:
        idx = rng.choice(len(X_train), sample_for_k, replace=False)
        Xk = X_train[idx]
    else:
        Xk = X_train

    rows = []
    models = {}
    for k in range(2, 11):
        print(f"K-means k={k} ...", flush=True)
        km = KMeans(n_clusters=k, n_init=10, random_state=seed)
        labels = km.fit_predict(Xk)
        sil_idx = rng.choice(len(Xk), min(12000, len(Xk)), replace=False)
        sil = silhouette_score(Xk[sil_idx], labels[sil_idx], sample_size=None) if k > 1 else np.nan
        rows.append({"k": k, "inertia": float(km.inertia_), "silhouette": float(sil),
                     "n_fit_rows": int(len(Xk))})
        models[k] = km
    k_table = pd.DataFrame(rows)
    k_table.to_csv(C.RQ_DIR / "kmeans_k_choice.csv", index=False)

    best_k = int(k_table.sort_values("silhouette", ascending=False).iloc[0]["k"])
    # Prefer three clusters when it is within 0.02 silhouette of the best and
    # at least as interpretable (elbow); we report both choices honestly.
    top3 = k_table[k_table["k"] == 3]
    if len(top3) and float(top3.iloc[0]["silhouette"]) >= float(k_table["silhouette"].max()) - 0.02:
        chosen_k = 3
    else:
        chosen_k = best_k
    km = models[chosen_k]
    labels_all = km.predict(X_all)
    all_phish["cluster"] = labels_all

    # PCA view fitted on the same training representation
    pca = PCA(n_components=2, random_state=seed).fit(X_train)
    take = rng.choice(len(X_all), min(20000, len(X_all)), replace=False)
    Z = pca.transform(X_all[take])
    lab = labels_all[take]

    profiles = []
    for c in range(chosen_k):
        grp = all_phish[all_phish["cluster"] == c]
        prof = {"cluster": int(c), "size": int(len(grp)),
                "share_pct": round(100 * len(grp) / len(all_phish), 2)}
        for f in feats:
            prof[f"{f}_mean"] = float(grp[f].mean())
        prof["top_TLDs"] = _top_tlds(grp["TLD"])
        prof["example_urls"] = " | ".join(grp["URL"].head(4).astype(str).tolist())
        prof["cluster_name"] = _name_cluster(pd.Series(prof))
        profiles.append(prof)
    profile_df = pd.DataFrame(profiles)
    profile_df.to_csv(C.RQ_DIR / "clustering_profiles.csv", index=False)

    # A compact, presentation-friendly profile table
    compact = profile_df[["cluster", "cluster_name", "size", "share_pct",
                          "URLLength_mean", "DomainLength_mean", "NoOfSubDomain_mean",
                          "NoOfDegitsInURL_mean", "SpacialCharRatioInURL_mean",
                          "IsHTTPS_mean", "top_TLDs"]].copy()
    compact.to_csv(C.RQ_DIR / "clustering_profiles_compact.csv", index=False)

    # Figures
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    axes[0].plot(k_table["k"], k_table["inertia"], marker="o", color="#2E86DE", linewidth=2)
    axes[0].set_xlabel("Number of clusters (k)")
    axes[0].set_ylabel("Inertia (within-cluster SSE)")
    axes[0].set_title("Elbow method")
    axes[1].plot(k_table["k"], k_table["silhouette"], marker="o", color="#E50914", linewidth=2)
    axes[1].axvline(chosen_k, color="#111827", linestyle="--", linewidth=1,
                    label=f"chosen k = {chosen_k}")
    axes[1].set_xlabel("Number of clusters (k)")
    axes[1].set_ylabel("Silhouette score")
    axes[1].set_title("Silhouette score (higher is better)")
    axes[1].legend(frameon=False)
    for ax in axes:
        ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(C.FIGURES / "14_kmeans_k_choice.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8.5, 6.2))
    cmap = plt.get_cmap("tab10", chosen_k)
    for c in range(chosen_k):
        m = lab == c
        ax.scatter(Z[m, 0], Z[m, 1], s=5, alpha=0.35, color=cmap(c),
                   label=f"C{c}: {profile_df.loc[c, 'cluster_name']} (n={int((lab==c).sum()):,})")
    ax.set_xlabel(f"PC1 ({100*pca.explained_variance_ratio_[0]:.1f}% variance)")
    ax.set_ylabel(f"PC2 ({100*pca.explained_variance_ratio_[1]:.1f}% variance)")
    ax.set_title(f"Phishing URL clusters in a 2D PCA view (k={chosen_k})")
    ax.legend(frameon=False, fontsize=7.5, markerscale=3)
    fig.tight_layout()
    fig.savefig(C.FIGURES / "15_clusters_pca.png")
    plt.close(fig)

    answer = {
        "n_phishing_clustered": int(len(all_phish)),
        "features": feats,
        "k_tested": [2, 3, 4, 5, 6, 7, 8, 9, 10],
        "best_silhouette_k": best_k,
        "chosen_k": chosen_k,
        "chosen_silhouette": float(k_table.loc[k_table["k"] == chosen_k, "silhouette"].iloc[0]),
        "best_silhouette": float(k_table["silhouette"].max()),
        "clusters": profile_df[["cluster", "cluster_name", "size", "share_pct",
                                "top_TLDs"]].to_dict(orient="records"),
        "caveat": "Clusters are descriptive patterns, not ground-truth phishing campaign categories.",
    }
    save_json(answer, C.RQ_DIR / "clustering_answer.json")
    print(json.dumps(answer, indent=2))
    return answer


if __name__ == "__main__":
    run()
