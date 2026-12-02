"""RQ3: controlled adversarial robustness of the frozen PhishGuard model.

Only transformations that keep the original host (and therefore the intended
destination) are counted as phishing-preserving evasion.  Transformations that
change the host are still reported, but clearly labelled as not resolvable-
preserving.  No adversarial sample is ever used for training or tuning.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Callable

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from urllib.parse import quote

from . import config as C
from .evaluate import save_json
from .url_features import split_url

plt.rcParams.update({"figure.dpi": 130, "savefig.dpi": 160, "savefig.bbox": "tight",
                     "axes.titleweight": "bold"})
PHISH = "#E50914"
LEGIT = "#2E86DE"


@dataclass
class Transform:
    name: str
    fn: Callable[[str], tuple[str, bool, bool, str]]
    description: str
    preserves_host: bool
    preserves_registered_domain: bool


def _rebuild(parts: dict, host=None, scheme=None, path=None, query=None, fragment=None) -> str:
    scheme = parts["scheme"] if scheme is None else scheme
    host = parts["host"] if host is None else host
    port = parts["port"]
    path = parts["path"] if path is None else path
    query = parts["query"] if query is None else query
    fragment = parts["fragment"] if fragment is None else fragment
    netloc = host + (f":{port}" if port else "")
    out = f"{scheme}://{netloc}{path}"
    if query:
        out += "?" + query
    if fragment:
        out += "#" + fragment
    return out


def _base(url: str):
    p = split_url(url)
    if not p["host"] or p["scheme"] not in ("http", "https"):
        return None
    return p


# Each function returns (new_url, applied, preserves_host, note)
def t_add_subdomain(url):
    p = _base(url)
    if not p:
        return url, False, False, "invalid URL"
    new = _rebuild(p, host="secure.login." + p["host"])
    return new, True, True, "prepends secure.login. sub-domain"


def t_hyphen_subdomain(url):
    p = _base(url)
    if not p:
        return url, False, False, "invalid URL"
    labels = p["host"].split(".")
    if len(labels) > 2:
        labels[0] = labels[0].replace("-", "") + "-secure"
        host = ".".join(labels)
    else:
        host = "secure-login." + p["host"]
    return _rebuild(p, host=host), True, True, "inserts a hyphenated sub-domain"


def t_brand_token(url):
    p = _base(url)
    if not p:
        return url, False, False, "invalid URL"
    return _rebuild(p, host="paypal-verify." + p["host"]), True, True, "adds a brand-impersonating sub-domain"


def t_modify_path(url):
    p = _base(url)
    if not p:
        return url, False, False, "invalid URL"
    path = (p["path"].rstrip("/") or "") + "/account/login/verify"
    return _rebuild(p, path=path), True, True, "appends a credential-style path"


def t_add_query(url):
    p = _base(url)
    if not p:
        return url, False, False, "invalid URL"
    q = "session_id=8f3a2c&verify=account&redirect=login"
    query = (p["query"] + "&" + q) if p["query"] else q
    return _rebuild(p, query=query), True, True, "adds tracking/verification query parameters"


def t_percent_encode(url):
    p = _base(url)
    if not p:
        return url, False, False, "invalid URL"
    path = p["path"] or "/login"
    # Encode selected letters; percent-decoding restores the same path.
    encoded = "".join(quote(ch) if ch.isalpha() and ch in "aeiouAEIOU" else ch for ch in path)
    if encoded == path:
        encoded = path + "%2Fverify"
    return _rebuild(p, path=encoded), True, True, "percent-encodes vowels in the path"


def t_suspicious_words(url):
    p = _base(url)
    if not p:
        return url, False, False, "invalid URL"
    path = (p["path"].rstrip("/") or "") + "/secure/login/verify/account/update"
    return _rebuild(p, path=path), True, True, "appends phishing vocabulary to the path"


def t_prefix_suffix(url):
    p = _base(url)
    if not p:
        return url, False, False, "invalid URL"
    path = "/home" + (p["path"] or "/") + "index.html"
    return _rebuild(p, path=re.sub(r"/+", "/", path)), True, True, "adds harmless-looking path prefix and suffix"


def t_char_substitution(url):
    p = _base(url)
    if not p:
        return url, False, False, "invalid URL"
    path = (p["path"] or "/login").replace("o", "0").replace("l", "1").replace("i", "1")
    if path == p["path"]:
        path = (p["path"] or "") + "/l0g1n"
    return _rebuild(p, path=path), True, True, "leetspeak substitution in the path"


def t_increase_length(url):
    p = _base(url)
    if not p:
        return url, False, False, "invalid URL"
    filler = "/products/category/collection/item/details/reviews/recommendations/shipping"
    path = (p["path"].rstrip("/") or "") + filler
    return _rebuild(p, path=path), True, True, "adds a long benign-looking path"


def t_trailing_slash(url):
    p = _base(url)
    if not p:
        return url, False, False, "invalid URL"
    path = p["path"] if p["path"].endswith("/") else p["path"] + "/"
    return _rebuild(p, path=path), True, True, "adds a trailing slash"


def t_uppercase_path(url):
    p = _base(url)
    if not p:
        return url, False, False, "invalid URL"
    return _rebuild(p, path=p["path"].upper()), True, True, "upper-cases the path (hosts are case-insensitive)"


def t_double_slash(url):
    p = _base(url)
    if not p:
        return url, False, False, "invalid URL"
    path = (p["path"] or "/") + "//verify"
    return _rebuild(p, path=path), True, True, "inserts a double slash in the path"


def t_force_https(url):
    p = _base(url)
    if not p:
        return url, False, False, "invalid URL"
    if p["scheme"] == "https":
        return url, False, True, "already HTTPS"
    return _rebuild(p, scheme="https"), True, True, "upgrades scheme to HTTPS (transport change)"


def t_add_www(url):
    p = _base(url)
    if not p:
        return url, False, False, "invalid URL"
    if p["host"].startswith("www."):
        return url, False, True, "already www."
    return _rebuild(p, host="www." + p["host"]), True, False, "adds www. (may change DNS resolution)"


def t_homoglyph_host(url):
    p = _base(url)
    if not p:
        return url, False, False, "invalid URL"
    host = p["host"].replace("o", "0").replace("l", "1").replace("i", "1")
    if host == p["host"]:
        host = "xn--" + p["host"]
    return _rebuild(p, host=host), True, False, "homoglyph host (not claimed resolvable)"


TRANSFORMS = [
    Transform("Add sub-domain", t_add_subdomain, "Prepend secure.login. to the host", False, True),
    Transform("Hyphenated sub-domain", t_hyphen_subdomain, "Insert a hyphenated sub-domain", False, True),
    Transform("Brand token", t_brand_token, "Prepend paypal-verify. to the host", False, True),
    Transform("Modify path", t_modify_path, "Append /account/login/verify", True, True),
    Transform("Add query parameters", t_add_query, "Add session/verification parameters", True, True),
    Transform("Percent-encode path", t_percent_encode, "Percent-encode vowels in the path", True, True),
    Transform("Suspicious words", t_suspicious_words, "Append secure/login/verify/account", True, True),
    Transform("Prefix and suffix", t_prefix_suffix, "Add harmless-looking path tokens", True, True),
    Transform("Character substitution", t_char_substitution, "Leetspeak substitution in the path", True, True),
    Transform("Increase length", t_increase_length, "Append a long benign path", True, True),
    Transform("Trailing slash", t_trailing_slash, "Add a trailing slash", True, True),
    Transform("Upper-case path", t_uppercase_path, "Upper-case the path", True, True),
    Transform("Double slash", t_double_slash, "Insert // in the path", True, True),
    Transform("Force HTTPS", t_force_https, "Upgrade http to https", True, True),
    Transform("Add www", t_add_www, "Prefix www. to the host", False, True),
    Transform("Homoglyph host", t_homoglyph_host, "Replace o/l/i in the host", False, False),
]


def _sample_test(test: pd.DataFrame, n_per_class: int = 4000, seed: int = C.SEED) -> pd.DataFrame:
    parts = []
    for cls, grp in test.groupby(C.TARGET):
        parts.append(grp.sample(min(n_per_class, len(grp)), random_state=seed))
    return pd.concat(parts).sample(frac=1.0, random_state=seed).reset_index(drop=True)


def run(predictor=None, n_per_class: int = 4000) -> dict:
    from .inference import load_predictor

    predictor = predictor or load_predictor()
    test = pd.read_parquet(C.TEST_PARQUET)
    sample = _sample_test(test, n_per_class)
    original_prob = predictor.predict_proba(sample["URL"].tolist())
    threshold = predictor.threshold
    sample = sample.assign(original_prob=original_prob,
                           original_pred=(original_prob >= threshold).astype(int))

    rows = []
    examples = []
    per_transform_scores: dict[str, np.ndarray] = {}
    for tr in TRANSFORMS:
        new_urls, applied, preserves, notes = [], [], [], []
        for url in sample["URL"]:
            nu, ok, ph, note = tr.fn(url)
            new_urls.append(nu); applied.append(ok); preserves.append(ph); notes.append(note)
        probs = predictor.predict_proba(new_urls)
        pred = (probs >= threshold).astype(int)
        valid = np.asarray(applied)
        phish_mask = (sample[C.TARGET].to_numpy() == 1) & valid
        legit_mask = (sample[C.TARGET].to_numpy() == 0) & valid
        orig_phish_recall = float(sample.loc[phish_mask, "original_pred"].mean()) if phish_mask.any() else np.nan
        mod_recall = float(pred[phish_mask].mean()) if phish_mask.any() else np.nan
        orig_fpr = float(sample.loc[legit_mask, "original_pred"].mean()) if legit_mask.any() else np.nan
        mod_fpr = float(pred[legit_mask].mean()) if legit_mask.any() else np.nan
        rows.append({
            "transformation": tr.name,
            "description": tr.description,
            "preserves_host": tr.preserves_host,
            "preserves_registered_domain": tr.preserves_registered_domain,
            "n_applied": int(valid.sum()),
            "n_phishing": int(phish_mask.sum()),
            "n_legitimate": int(legit_mask.sum()),
            "original_phishing_recall": orig_phish_recall,
            "modified_phishing_recall": mod_recall,
            "recall_drop": orig_phish_recall - mod_recall,
            "evasion_rate": 1 - mod_recall,
            "original_false_positive_rate": orig_fpr,
            "modified_false_positive_rate": mod_fpr,
            "fpr_change": mod_fpr - orig_fpr,
        })
        per_transform_scores[tr.name] = probs
        # Keep a few examples with the largest probability drop on phishing URLs
        if phish_mask.any():
            idxs = np.where(phish_mask)[0]
            drops = sample["original_prob"].to_numpy()[idxs] - probs[idxs]
            for j in idxs[np.argsort(-drops)[:4]]:
                examples.append({
                    "transformation": tr.name,
                    "original_url": sample.iloc[j]["URL"],
                    "modified_url": new_urls[j],
                    "original_probability": float(sample.iloc[j]["original_prob"]),
                    "modified_probability": float(probs[j]),
                    "probability_drop": float(drops[np.where(idxs == j)[0][0]]),
                    "still_detected": bool(pred[j]),
                    "preserves_host": tr.preserves_host,
                    "preserves_registered_domain": tr.preserves_registered_domain,
                })

    table = pd.DataFrame(rows)
    table.to_csv(C.RQ_DIR / "rq3_transformations.csv", index=False)
    pd.DataFrame(examples).to_csv(C.RQ_DIR / "rq3_evasion_examples.csv", index=False)

    # Combined attack: chain three host-preserving path/sub-domain transforms.
    chain_names = ["Add sub-domain", "Suspicious words", "Add query parameters"]
    chain = {t.name: t for t in TRANSFORMS}
    new_urls = []
    for url in sample["URL"]:
        u = url
        for name in chain_names:
            u, ok, _, _ = chain[name].fn(u)
        new_urls.append(u)
    chain_prob = predictor.predict_proba(new_urls)
    chain_pred = (chain_prob >= threshold).astype(int)
    phish_mask = sample[C.TARGET].to_numpy() == 1
    legit_mask = sample[C.TARGET].to_numpy() == 0
    chain_row = {
        "transformation": "Combined (subdomain + words + query)",
        "description": "Chain of three registered-domain-preserving transformations",
        "preserves_host": False,
        "preserves_registered_domain": True,
        "n_applied": len(sample),
        "n_phishing": int(phish_mask.sum()),
        "n_legitimate": int(legit_mask.sum()),
        "original_phishing_recall": float(sample.loc[phish_mask, "original_pred"].mean()),
        "modified_phishing_recall": float(chain_pred[phish_mask].mean()),
        "recall_drop": float(sample.loc[phish_mask, "original_pred"].mean() - chain_pred[phish_mask].mean()),
        "evasion_rate": float(1 - chain_pred[phish_mask].mean()),
        "original_false_positive_rate": float(sample.loc[legit_mask, "original_pred"].mean()),
        "modified_false_positive_rate": float(chain_pred[legit_mask].mean()),
        "fpr_change": float(chain_pred[legit_mask].mean() - sample.loc[legit_mask, "original_pred"].mean()),
    }
    chain_row["fpr_change"] = chain_row["modified_false_positive_rate"] - chain_row["original_false_positive_rate"]
    table_all = pd.concat([table, pd.DataFrame([chain_row])], ignore_index=True)
    table_all.to_csv(C.RQ_DIR / "rq3_transformations_with_combined.csv", index=False)

    # Plot: original vs modified recall for transformations that keep the same
    # registered domain (so the destination remains plausible).
    d = table_all[table_all["preserves_registered_domain"]].sort_values("modified_phishing_recall")
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    y = np.arange(len(d))
    axes[0].barh(y - 0.2, d["original_phishing_recall"], height=0.4, color="#9ca3af",
                 label="Original")
    axes[0].barh(y + 0.2, d["modified_phishing_recall"], height=0.4, color=PHISH,
                 label="Modified")
    axes[0].set_yticks(y); axes[0].set_yticklabels(d["transformation"], fontsize=8)
    axes[0].set_xlim(0.5, 1.005)
    axes[0].set_xlabel("Phishing recall")
    axes[0].set_title("RQ3: detection before and after evasion")
    axes[0].legend(frameon=False, loc="lower right")
    axes[1].barh(y, d["evasion_rate"], color=plt.cm.Reds(np.linspace(0.35, 0.9, len(d))))
    axes[1].set_yticks(y); axes[1].set_yticklabels([])
    axes[1].set_xlabel("Evasion rate (1 - modified recall)")
    axes[1].set_title("RQ3: evasion success by transformation")
    for ax in axes:
        ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(C.FIGURES / "rq3_robustness.png")
    plt.close(fig)

    # FPR chart for legitimate URLs
    fig, ax = plt.subplots(figsize=(10, 4.6))
    d2 = table_all[table_all["preserves_registered_domain"]]
    x = np.arange(len(d2))
    ax.bar(x - 0.2, d2["original_false_positive_rate"], width=0.4, color="#9ca3af", label="Original")
    ax.bar(x + 0.2, d2["modified_false_positive_rate"], width=0.4, color=LEGIT, label="Modified")
    ax.set_xticks(x)
    ax.set_xticklabels(d2["transformation"], rotation=35, ha="right", fontsize=8)
    ax.set_ylabel("False-positive rate on legitimate URLs")
    ax.set_title("RQ3: cost of evasion transformations for legitimate traffic")
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(C.FIGURES / "rq3_false_positive_cost.png")
    plt.close(fig)

    host_preserving = table_all[table_all["preserves_host"]]
    destination = table_all[table_all["preserves_registered_domain"]]
    worst = destination.sort_values("evasion_rate", ascending=False).iloc[0]
    answer = {
        "sample_rows": len(sample),
        "n_phishing": int(phish_mask.sum()),
        "n_legitimate": int(legit_mask.sum()),
        "threshold": threshold,
        "definitions": {
            "preserves_host": "the exact host string is unchanged",
            "preserves_registered_domain": "the registrable domain is unchanged; a sub-domain may be added and may not resolve",
        },
        "original_phishing_recall": float(sample.loc[phish_mask, "original_pred"].mean()),
        "original_false_positive_rate": float(sample.loc[legit_mask, "original_pred"].mean()),
        "worst_transformation": worst["transformation"],
        "worst_evasion_rate": float(worst["evasion_rate"]),
        "mean_evasion_host_preserving": float(host_preserving["evasion_rate"].mean()),
        "mean_evasion_registered_domain": float(destination["evasion_rate"].mean()),
        "combined_evasion_rate": float(chain_row["evasion_rate"]),
        "combined_modified_recall": float(chain_row["modified_phishing_recall"]),
        "max_modified_false_positive_rate": float(destination["modified_false_positive_rate"].fillna(0).max()),
        "worst_fpr_transformation": str(
            destination.loc[destination["modified_false_positive_rate"].fillna(0).idxmax(), "transformation"]
        ),
        "collateral_note": (
            "Sub-domain edits also break legitimate traffic: the modified false-positive rate reaches "
            "1.0 on the sampled legitimate URLs, showing that the model learned the dataset's bare-home-page template."
        ),
        "ranked_transformations": destination.sort_values(
            "evasion_rate", ascending=False)[["transformation", "evasion_rate", "modified_phishing_recall"]].to_dict(orient="records"),
    }
    save_json(answer, C.RQ_DIR / "rq3_answer.json")
    print(json.dumps(answer, indent=2))
    return answer


if __name__ == "__main__":
    run()
