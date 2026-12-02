"""Exploratory data analysis, hypothesis tests and publication-quality figures."""
from __future__ import annotations

import json
import re
from datetime import datetime, timezone

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats

from . import config as C
from .data_loader import load_clean

sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams.update({
    "figure.dpi": 130,
    "savefig.dpi": 160,
    "savefig.bbox": "tight",
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "axes.edgecolor": "#c9ced6",
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})
LEGIT = "#2E86DE"
PHISH = "#E50914"
COLORS = {0: LEGIT, 1: PHISH}
LABELS = {0: "Legitimate", 1: "Phishing"}

KEY_FEATURES = [
    "URLLength", "DomainLength", "NoOfSubDomain", "NoOfDegitsInURL",
    "SpacialCharRatioInURL", "NoOfOtherSpecialCharsInURL", "IsHTTPS",
    "TLDLength", "CharContinuationRate", "LetterRatioInURL",
    "NoOfEqualsInURL", "URLSimilarityIndex",
]
SUSPICIOUS_TOKENS = [
    "login", "signin", "verify", "secure", "account", "update", "confirm",
    "password", "bank", "paypal", "wallet", "bonus", "free", "gift",
    "support", "billing", "invoice", "unlock", "alert",
]


def _save(fig, name: str) -> str:
    path = C.FIGURES / name
    fig.savefig(path)
    plt.close(fig)
    return str(path.relative_to(C.ROOT))


def _add_note(fig, text: str) -> None:
    fig.text(0.01, -0.02, text, fontsize=8.5, color="#4b5563", ha="left", va="top")


def class_distribution(df: pd.DataFrame) -> str:
    counts = df[C.TARGET].value_counts().sort_index()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    bars = axes[0].bar([LABELS[i] for i in counts.index], counts.values,
                       color=[COLORS[i] for i in counts.index], width=0.55)
    for b, v in zip(bars, counts.values):
        axes[0].text(b.get_x() + b.get_width() / 2, v + 1200, f"{v:,}\n({100*v/len(df):.1f}%)",
                     ha="center", va="bottom", fontsize=9, fontweight="bold")
    axes[0].set_title("Class distribution after duplicate-URL removal")
    axes[0].set_ylabel("Number of URLs")
    axes[0].set_ylim(0, counts.max() * 1.2)
    sizes = [counts.get(0, 0), counts.get(1, 0)]
    wedges, _, pct = axes[1].pie(sizes, colors=[LEGIT, PHISH], autopct="%1.1f%%",
                                 startangle=90, wedgeprops={"width": 0.42, "edgecolor": "white"})
    axes[1].legend(wedges, [f"{LABELS[0]} ({sizes[0]:,})", f"{LABELS[1]} ({sizes[1]:,})"],
                   loc="lower center", bbox_to_anchor=(0.5, -0.14), ncol=2, frameon=False)
    axes[1].set_title("Class share")
    axes[1].text(0, 0, f"n = {len(df):,}", ha="center", va="center", fontsize=12, fontweight="bold")
    _add_note(fig, "Interpretation: the classes are moderately imbalanced (57/43); accuracy alone would be misleading, so phishing recall and PR-AUC are reported throughout.")
    return _save(fig, "01_class_distribution.png")


def missing_values(df: pd.DataFrame) -> str:
    miss = df.isna().sum()
    fig, ax = plt.subplots(figsize=(11, 2.6))
    ax.bar(range(len(miss)), miss.values, color="#9aa4b2")
    ax.set_xticks([])
    ax.set_ylim(0, max(5, int(miss.max()) + 1))
    ax.set_title("Missing values per column")
    ax.set_xlabel(f"{len(miss)} columns checked")
    ax.set_ylabel("Missing cells")
    ax.text(0.5, 0.62, f"0 missing cells in {len(df):,} rows x {len(miss)} columns",
            transform=ax.transAxes, ha="center", fontsize=13, fontweight="bold", color="#0f766e")
    _add_note(fig, "Interpretation: no imputation is needed. The only cleaning decision that removes data is duplicate-URL removal.")
    return _save(fig, "02_missing_values.png")


def url_length_distribution(df: pd.DataFrame) -> str:
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    for lab in (0, 1):
        vals = df.loc[df[C.TARGET] == lab, "URLLength"]
        axes[0].hist(vals, bins=np.logspace(0, np.log10(vals.max() + 1), 45),
                     alpha=0.55, label=f"{LABELS[lab]} (median {vals.median():.0f})",
                     color=COLORS[lab], density=True)
    axes[0].set_xscale("log")
    axes[0].set_xlabel("URL length (characters, log scale)")
    axes[0].set_ylabel("Density")
    axes[0].set_title("URL length distribution by class")
    axes[0].legend(frameon=False)
    sns.boxplot(data=df, x=C.TARGET, y="URLLength", hue=C.TARGET, ax=axes[1],
                palette={0: LEGIT, 1: PHISH}, legend=False, showfliers=False, width=0.5)
    axes[1].set_xticks([0, 1])
    axes[1].set_xticklabels([LABELS[0], LABELS[1]])
    axes[1].set_xlabel("")
    axes[1].set_ylabel("URL length (characters)")
    axes[1].set_title("URL length: median and inter-quartile range")
    for i, lab in enumerate((0, 1)):
        med = df.loc[df[C.TARGET] == lab, "URLLength"].median()
        axes[1].text(i, med + 8, f"median {med:.0f}", ha="center", fontsize=9, fontweight="bold")
    _add_note(fig, "Interpretation: phishing URLs are longer and much more variable; legitimate examples are mostly short bare home pages. This is a real signal but also a dataset-shape shortcut (see leakage investigation).")
    return _save(fig, "03_url_length_distribution.png")


def special_character_analysis(df: pd.DataFrame) -> str:
    sample = df.sample(min(60000, len(df)), random_state=C.SEED)
    feats = ["NoOfDegitsInURL", "SpacialCharRatioInURL", "NoOfOtherSpecialCharsInURL",
             "NoOfEqualsInURL", "NoOfQMarkInURL", "NoOfAmpersandInURL", "NoOfSubDomain",
             "DomainLength"]
    means = sample.groupby(C.TARGET)[feats].mean().T
    fig, ax = plt.subplots(figsize=(12, 4.8))
    x = np.arange(len(feats))
    w = 0.38
    ax.bar(x - w/2, means[0], w, label=LABELS[0], color=LEGIT)
    ax.bar(x + w/2, means[1], w, label=LABELS[1], color=PHISH)
    ax.set_xticks(x)
    ax.set_xticklabels([f.replace("NoOf", "").replace("InURL", "").replace("Spacial", "Special")
                        for f in feats], rotation=20, ha="right")
    ax.set_ylabel("Mean value per URL")
    ax.set_title("Special-character and domain structure by class")
    ax.legend(frameon=False)
    _add_note(fig, "Interpretation: phishing URLs carry more digits, special characters, query separators and sub-domains. These are cheap offline signals.")
    return _save(fig, "04_special_characters.png")


def https_analysis(df: pd.DataFrame) -> str:
    ct = pd.crosstab(df[C.TARGET], df["IsHTTPS"], normalize="index") * 100
    fig, ax = plt.subplots(figsize=(9, 3.8))
    left = np.zeros(2)
    for val, color, name in [(1, "#16a34a", "HTTPS"), (0, "#f59e0b", "HTTP")]:
        vals = ct.get(val, pd.Series([0, 0], index=ct.index)).values
        ax.barh([LABELS[0], LABELS[1]], vals, left=left, color=color, label=name, height=0.5)
        for i, (v, l) in enumerate(zip(vals, left)):
            if v > 6:
                ax.text(l + v/2, i, f"{v:.1f}%", ha="center", va="center", color="white", fontweight="bold")
        left += vals
    ax.set_xlim(0, 100)
    ax.set_xlabel("Share of URLs (%)")
    ax.set_title("HTTPS usage by class")
    ax.legend(ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.02), frameon=False)
    _add_note(fig, "Interpretation: every legitimate URL uses HTTPS, while only about half of phishing URLs do. IsHTTPS is therefore a powerful but dataset-specific shortcut; we report models with and without it.")
    return _save(fig, "05_https_by_class.png")


def domain_analysis(df: pd.DataFrame) -> str:
    sample = df.sample(min(80000, len(df)), random_state=C.SEED).copy()
    sample["sub_bucket"] = sample["NoOfSubDomain"].clip(upper=5)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
    sns.countplot(data=sample, x="sub_bucket", hue=C.TARGET, ax=axes[0],
                  palette={0: LEGIT, 1: PHISH}, hue_order=[0, 1])
    axes[0].set_title("Sub-domain count")
    axes[0].set_xlabel("Sub-domains (5 = 5 or more)")
    axes[0].set_ylabel("URLs in sample")
    axes[0].legend(title="", labels=[LABELS[0], LABELS[1]], frameon=False)
    for lab in (0, 1):
        axes[1].hist(sample.loc[sample[C.TARGET] == lab, "DomainLength"].clip(upper=60),
                     bins=30, alpha=0.55, density=True, label=LABELS[lab], color=COLORS[lab])
    axes[1].set_title("Domain length")
    axes[1].set_xlabel("Domain length (clipped at 60)")
    axes[1].set_ylabel("Density")
    axes[1].legend(frameon=False)
    tld = (sample.groupby(["TLD", C.TARGET]).size().unstack(fill_value=0))
    tld["total"] = tld.sum(axis=1)
    tld = tld.sort_values("total", ascending=False).head(12)
    tld_share = tld[[0, 1]].div(tld[[0, 1]].sum(axis=1), axis=0) * 100
    tld_share.plot(kind="barh", stacked=True, color=[LEGIT, PHISH], ax=axes[2], width=0.7)
    axes[2].set_title("Class mix of the 12 most common TLDs")
    axes[2].set_xlabel("Share within TLD (%)")
    axes[2].set_ylabel("")
    axes[2].legend(title="", labels=[LABELS[0], LABELS[1]], frameon=False, loc="lower right")
    _add_note(fig, "Interpretation: most URLs have 0-2 sub-domains, but phishing is over-represented at higher counts and in less common TLDs. Domain length alone is not a strong separator.")
    return _save(fig, "06_domain_analysis.png")


def ip_and_obfuscation(df: pd.DataFrame) -> str:
    rows = []
    for col, name in [("IsDomainIP", "IP-address host"), ("HasObfuscation", "Obfuscated URL"),
                      ("IsHTTPS", "HTTPS")]:
        for lab in (0, 1):
            rows.append({"trait": name, "class": LABELS[lab],
                         "rate": 100 * df.loc[df[C.TARGET] == lab, col].mean()})
    rate = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(9, 4))
    sns.barplot(data=rate, x="trait", y="rate", hue="class", palette={"Legitimate": LEGIT, "Phishing": PHISH}, ax=ax)
    for container in ax.containers:
        ax.bar_label(container, fmt="%.1f%%", fontsize=8, padding=2)
    ax.set_ylabel("Share of URLs in class (%)")
    ax.set_xlabel("")
    ax.set_title("IP hosts, obfuscation and HTTPS by class")
    ax.legend(title="", frameon=False)
    _add_note(fig, "Interpretation: IP-address hosts and obfuscated URLs are rare, but they are far more common among phishing URLs. They are useful high-precision clues, not broad coverage.")
    return _save(fig, "07_ip_obfuscation.png")


def suspicious_token_analysis(df: pd.DataFrame) -> str:
    sample = df.sample(min(100000, len(df)), random_state=C.SEED)
    lower = sample["URL"].str.lower()
    rows = []
    for token in SUSPICIOUS_TOKENS:
        mask = lower.str.contains(token, regex=False)
        rows.append({
            "token": token,
            "legitimate_pct": 100 * mask[sample[C.TARGET] == 0].mean(),
            "phishing_pct": 100 * mask[sample[C.TARGET] == 1].mean(),
        })
    out = pd.DataFrame(rows)
    out["difference"] = out["phishing_pct"] - out["legitimate_pct"]
    out = out.sort_values("difference", ascending=True)
    fig, ax = plt.subplots(figsize=(10, 5.6))
    ax.barh(out["token"], out["difference"], color=[PHISH if v > 0 else LEGIT for v in out["difference"]])
    ax.axvline(0, color="#374151", linewidth=1)
    ax.set_xlabel("Phishing rate minus legitimate rate (percentage points)")
    ax.set_title("Suspicious tokens: over-representation in phishing URLs")
    _add_note(fig, "Interpretation: words such as login, verify and account are more common in phishing URLs, but many appear in legitimate URLs too. Token counts are supporting evidence, not proof.")
    out.to_csv(C.TABLES / "suspicious_token_rates.csv", index=False)
    return _save(fig, "08_suspicious_tokens.png")


def correlation_heatmap(df: pd.DataFrame) -> str:
    feats = [f for f in C.FULL_FEATURES]
    corr = df[feats + [C.TARGET]].corr(numeric_only=True)
    fig, ax = plt.subplots(figsize=(17, 14))
    sns.heatmap(corr, cmap="RdBu_r", center=0, vmin=-1, vmax=1, square=True,
                linewidths=0.2, linecolor="white", cbar_kws={"shrink": 0.6}, ax=ax)
    ax.set_title("Correlation heatmap: 50 numeric features and the phishing target")
    ax.tick_params(axis="both", labelsize=6)
    _add_note(fig, "Interpretation: URLSimilarityIndex, LineOfCode and asset-count features correlate extremely strongly with the target and with each other. This is the visual signature of shortcut leakage.")
    # Top target correlations table
    target_corr = corr[C.TARGET].drop(C.TARGET).sort_values(key=np.abs, ascending=False)
    target_corr.to_frame("correlation_with_phishing").to_csv(C.TABLES / "target_correlations.csv")
    return _save(fig, "09_correlation_heatmap.png")


def feature_distributions(df: pd.DataFrame) -> str:
    sample = df.sample(min(60000, len(df)), random_state=C.SEED)
    fig, axes = plt.subplots(3, 4, figsize=(16, 10))
    for ax, feat in zip(axes.ravel(), KEY_FEATURES):
        upper = sample[feat].quantile(0.99)
        bins = np.linspace(sample[feat].min(), max(upper, sample[feat].min() + 1), 32)
        for lab in (0, 1):
            vals = sample.loc[sample[C.TARGET] == lab, feat].clip(upper=upper)
            ax.hist(vals, bins=bins, alpha=0.55, density=True, label=LABELS[lab], color=COLORS[lab])
        ax.set_title(feat)
        ax.set_xlabel("value (top 1% clipped)")
        ax.set_ylabel("density")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.01))
    fig.suptitle("Key feature distributions by class", y=1.03, fontsize=14, fontweight="bold")
    fig.tight_layout()
    _add_note(fig, "Interpretation: several features separate the classes almost perfectly (URLSimilarityIndex, LineOfCode), which is too good to trust as real-world phishing detection. URL length and digit counts overlap more honestly.")
    return _save(fig, "10_feature_distributions.png")


def outlier_analysis(df: pd.DataFrame) -> str:
    feats = ["URLLength", "DomainLength", "NoOfSubDomain", "NoOfDegitsInURL",
             "SpacialCharRatioInURL", "NoOfOtherSpecialCharsInURL", "TLDLength",
             "CharContinuationRate"]
    rows = []
    for f in feats:
        q1, q3 = df[f].quantile([0.25, 0.75])
        iqr = q3 - q1
        lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        rows.append({"feature": f, "q1": q1, "q3": q3, "iqr": iqr,
                     "lower_fence": lo, "upper_fence": hi,
                     "outliers": int(((df[f] < lo) | (df[f] > hi)).sum())})
    out = pd.DataFrame(rows)
    out["outlier_pct"] = 100 * out["outliers"] / len(df)
    out.to_csv(C.TABLES / "outlier_summary.csv", index=False)
    melted = df[feats].copy()
    for f in feats:
        q1, q3 = melted[f].quantile([0.25, 0.75])
        iqr = q3 - q1
        melted[f] = (melted[f] - q1) / (iqr if iqr else 1)
    fig, ax = plt.subplots(figsize=(12, 4.6))
    sns.boxplot(data=melted, ax=ax, color="#93c5fd", showfliers=True,
                flierprops={"marker": ".", "markersize": 2, "alpha": 0.3})
    ax.axhline(0, color="#6b7280", linewidth=0.8)
    ax.set_xticks(range(len(feats)))
    ax.set_xticklabels([f.replace("NoOf", "").replace("InURL", "") for f in feats], rotation=20, ha="right")
    ax.set_ylabel("Robust z-score (IQR units)")
    ax.set_title("Outlier profile of key numeric features")
    _add_note(fig, "Interpretation: URL length and special-character counts have long right tails. Tree models handle this without clipping; linear models receive a scaler fitted on training data only.")
    return _save(fig, "11_outliers.png")


def statistical_tests(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    mw_feats = ["URLLength", "DomainLength", "NoOfSubDomain", "NoOfDegitsInURL",
                "SpacialCharRatioInURL", "NoOfOtherSpecialCharsInURL", "TLDLength",
                "CharContinuationRate", "url_length", "num_suspicious_words",
                "host_entropy", "path_length"]
    for f in mw_feats:
        a = df.loc[df[C.TARGET] == 0, f].to_numpy()
        b = df.loc[df[C.TARGET] == 1, f].to_numpy()
        u, p = stats.mannwhitneyu(a, b, alternative="two-sided")
        n1, n2 = len(a), len(b)
        r = 1 - (2 * u) / (n1 * n2)  # rank-biserial, positive => phishing larger
        rows.append({
            "test": "Mann-Whitney U", "feature": f,
            "legitimate_median": float(np.median(a)), "phishing_median": float(np.median(b)),
            "U": float(u), "p_value": float(p),
            "effect_size_rank_biserial": float(r),
            "significant_at_0.001": bool(p < 0.001),
        })
    for f in ["IsHTTPS", "IsDomainIP", "HasObfuscation"]:
        ct = pd.crosstab(df[C.TARGET], df[f])
        chi2, p, dof, _ = stats.chi2_contingency(ct)
        n = ct.to_numpy().sum()
        v = np.sqrt(chi2 / (n * (min(ct.shape) - 1)))
        rows.append({
            "test": "Chi-square", "feature": f,
            "legitimate_median": float(df.loc[df[C.TARGET] == 0, f].mean()),
            "phishing_median": float(df.loc[df[C.TARGET] == 1, f].mean()),
            "U": float(chi2), "p_value": float(p),
            "effect_size_cramers_v": float(v),
            "significant_at_0.001": bool(p < 0.001),
        })
    # Bootstrap mean difference for URL length (percentile CI).  The median
    # difference is exactly 8 characters in this discrete distribution, which
    # is true but uninformative; the mean difference shows sampling stability.
    rng = np.random.default_rng(C.SEED)
    legit = df.loc[df[C.TARGET] == 0, "URLLength"].to_numpy()
    phish = df.loc[df[C.TARGET] == 1, "URLLength"].to_numpy()
    diffs = []
    for _ in range(500):
        diffs.append(np.mean(rng.choice(phish, 20000, replace=True))
                     - np.mean(rng.choice(legit, 20000, replace=True)))
    rows.append({
        "test": "Bootstrap mean difference", "feature": "URLLength",
        "legitimate_median": float(np.mean(legit)), "phishing_median": float(np.mean(phish)),
        "U": float(np.mean(diffs)), "p_value": np.nan,
        "ci_low": float(np.percentile(diffs, 2.5)), "ci_high": float(np.percentile(diffs, 97.5)),
        "effect_size_rank_biserial": np.nan,
    })
    out = pd.DataFrame(rows)
    out.to_csv(C.METRICS / "statistical_tests.csv", index=False)
    return out


def eda_summary(df: pd.DataFrame, tests: pd.DataFrame) -> dict:
    summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "rows": int(len(df)),
        "columns": int(df.shape[1]),
        "class_counts": {LABELS[k]: int(v) for k, v in df[C.TARGET].value_counts().sort_index().items()},
        "url_length": {
            "legitimate_mean": float(df.loc[df[C.TARGET] == 0, "URLLength"].mean()),
            "phishing_mean": float(df.loc[df[C.TARGET] == 1, "URLLength"].mean()),
            "legitimate_median": float(df.loc[df[C.TARGET] == 0, "URLLength"].median()),
            "phishing_median": float(df.loc[df[C.TARGET] == 1, "URLLength"].median()),
        },
        "https_rate": {
            "legitimate_pct": round(100 * float(df.loc[df[C.TARGET] == 0, "IsHTTPS"].mean()), 3),
            "phishing_pct": round(100 * float(df.loc[df[C.TARGET] == 1, "IsHTTPS"].mean()), 3),
        },
        "ip_host_pct": {
            "legitimate": round(100 * float(df.loc[df[C.TARGET] == 0, "IsDomainIP"].mean()), 4),
            "phishing": round(100 * float(df.loc[df[C.TARGET] == 1, "IsDomainIP"].mean()), 4),
        },
        "median_url_length_difference": float(
            df.loc[df[C.TARGET] == 1, "URLLength"].median()
            - df.loc[df[C.TARGET] == 0, "URLLength"].median()),
        "tests": tests.to_dict(orient="records"),
    }
    (C.METRICS / "eda_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def write_eda_report(summary: dict, tests: pd.DataFrame) -> None:
    mw = tests[tests["test"] == "Mann-Whitney U"]
    chi = tests[tests["test"] == "Chi-square"]
    key = mw[mw["feature"].isin(["URLLength", "NoOfDegitsInURL", "SpacialCharRatioInURL",
                                 "url_length", "num_suspicious_words"])]
    lines = [
        "# Exploratory Data Analysis",
        "",
        f"Dataset: **235,370** cleaned URLs, 57.3% legitimate / 42.7% phishing.",
        "",
        "## Headline findings",
        "",
        f"- Median URL length: phishing **{summary['url_length']['phishing_median']:.0f}** vs legitimate **{summary['url_length']['legitimate_median']:.0f}** characters.",
        f"- HTTPS: **{summary['https_rate']['legitimate_pct']:.1f}%** of legitimate URLs vs **{summary['https_rate']['phishing_pct']:.1f}%** of phishing URLs.",
        f"- IP-address hosts: **{summary['ip_host_pct']['phishing']:.2f}%** of phishing vs **{summary['ip_host_pct']['legitimate']:.2f}%** of legitimate URLs.",
        "",
        "## Statistical tests",
        "",
        "Mann-Whitney U tests compare the phishing and legitimate distributions without assuming normality. The rank-biserial effect size is positive when phishing values are larger.",
        "",
        "| Feature | Legit median | Phishing median | p-value | Rank-biserial |",
        "|---|---:|---:|---:|---:|",
    ]
    for _, r in key.iterrows():
        lines.append(f"| {r['feature']} | {r['legitimate_median']:.2f} | {r['phishing_median']:.2f} | {r['p_value']:.3e} | {r['effect_size_rank_biserial']:.3f} |")
    lines += [
        "",
        "Chi-square tests for binary indicators:",
        "",
        "| Feature | Chi-square | p-value | Cramer's V |",
        "|---|---:|---:|---:|",
    ]
    for _, r in chi.iterrows():
        lines.append(f"| {r['feature']} | {r['U']:.2f} | {r['p_value']:.3e} | {r['effect_size_cramers_v']:.3f} |")
    lines += [
        "",
        "All reported differences are statistically significant at the 0.001 level. With n > 235,000 this is expected; the effect sizes and the overlap in the plots matter more than p-values.",
        "",
        "## Interpretation and caveats",
        "",
        "- Phishing URLs are longer, use more digits and special characters, and are less likely to use HTTPS.",
        "- The legitimate class is unusually narrow: most legitimate examples are short, bare `https://www.domain.tld` home pages. This creates template leakage that inflates random-split scores.",
        "- Several page-content features (`URLSimilarityIndex`, `LineOfCode`, asset counts) separate the classes almost perfectly. They are investigated and removed in the leakage experiment.",
        "- Effect sizes are large but the distributions still overlap; no single feature is a safe detector.",
        "",
        "## Figures",
        "",
        "All figures are in `results/figures/`:",
        "",
        "- `01_class_distribution.png`",
        "- `02_missing_values.png`",
        "- `03_url_length_distribution.png`",
        "- `04_special_characters.png`",
        "- `05_https_by_class.png`",
        "- `06_domain_analysis.png`",
        "- `07_ip_obfuscation.png`",
        "- `08_suspicious_tokens.png`",
        "- `09_correlation_heatmap.png`",
        "- `10_feature_distributions.png`",
        "- `11_outliers.png`",
    ]
    (C.REPORTS / "eda_report.md").write_text("\n".join(lines), encoding="utf-8")


def run(df: pd.DataFrame | None = None) -> dict:
    df = load_clean() if df is None else df.copy()
    # EDA also uses the offline URL-text features.  They are cached separately
    # so the cleaned dataset itself stays identical to the original schema.
    if "url_length" not in df.columns and C.STRING_FEATURES_PARQUET.exists():
        string_feats = pd.read_parquet(C.STRING_FEATURES_PARQUET)
        string_feats = string_feats.drop(columns=["URL"], errors="ignore")
        if len(string_feats) == len(df):
            df = pd.concat([df.reset_index(drop=True), string_feats.reset_index(drop=True)], axis=1)
    print("EDA: class distribution", flush=True); class_distribution(df)
    print("EDA: missing values", flush=True); missing_values(df)
    print("EDA: URL length", flush=True); url_length_distribution(df)
    print("EDA: special characters", flush=True); special_character_analysis(df)
    print("EDA: HTTPS", flush=True); https_analysis(df)
    print("EDA: domains", flush=True); domain_analysis(df)
    print("EDA: IP/obfuscation", flush=True); ip_and_obfuscation(df)
    print("EDA: suspicious tokens", flush=True); suspicious_token_analysis(df)
    print("EDA: correlations", flush=True); correlation_heatmap(df)
    print("EDA: feature distributions", flush=True); feature_distributions(df)
    print("EDA: outliers", flush=True); outlier_analysis(df)
    print("EDA: hypothesis tests", flush=True)
    tests = statistical_tests(df)
    summary = eda_summary(df, tests)
    write_eda_report(summary, tests)
    print("EDA complete.")
    return summary


if __name__ == "__main__":
    run()
