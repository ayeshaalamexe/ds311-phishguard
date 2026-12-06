"""URL feature code shared by the notebook and the Streamlit app.
Everything here works on the URL TEXT only. A URL is never opened or visited."""
import math
import re

import numpy as np
import pandas as pd

COMMON_TLDS = {"com", "org", "net", "edu", "gov"}
SHORTENERS = {"bit.ly", "tinyurl.com", "t.co", "goo.gl", "ow.ly", "is.gd",
              "buff.ly", "cutt.ly", "rebrand.ly", "shorturl.at"}
SUSPICIOUS_WORDS = ["login", "signin", "verify", "secure", "account", "update",
                    "bank", "confirm", "password", "paypal", "wallet", "webscr",
                    "free", "bonus"]

# the order of this list is the column order used by the model
FEATURE_NAMES = [
    "url_length", "domain_length", "is_ip", "tld_length", "num_subdomains",
    "num_dots_in_host", "num_hyphens_in_host", "num_digits_in_host",
    "longest_host_label", "num_letters", "letter_ratio", "num_digits",
    "digit_ratio", "num_equals", "num_qmark", "num_ampersand", "num_at",
    "num_other_special", "special_ratio", "num_slashes", "path_length",
    "query_length", "has_query", "num_percent", "has_obfuscation",
    "is_https", "has_www", "has_port", "entropy", "longest_digit_run",
    "num_suspicious_words", "is_shortener", "common_tld",
]

# plain-English names, used in the app
FEATURE_TEXT = {
    "url_length": "URL length",
    "domain_length": "Domain length",
    "is_ip": "Domain is an IP address",
    "tld_length": "Length of the ending (TLD)",
    "num_subdomains": "Number of sub-domains",
    "num_dots_in_host": "Dots in the domain",
    "num_hyphens_in_host": "Hyphens in the domain",
    "num_digits_in_host": "Digits in the domain",
    "longest_host_label": "Longest part of the domain",
    "num_letters": "Number of letters",
    "letter_ratio": "Share of letters",
    "num_digits": "Number of digits",
    "digit_ratio": "Share of digits",
    "num_equals": "Number of '=' signs",
    "num_qmark": "Number of '?' signs",
    "num_ampersand": "Number of '&' signs",
    "num_at": "Number of '@' signs",
    "num_other_special": "Other special characters",
    "special_ratio": "Share of non-letter, non-digit characters",
    "num_slashes": "Number of '/' signs",
    "path_length": "Path length",
    "query_length": "Query (after '?') length",
    "has_query": "Has a query part",
    "num_percent": "Number of '%' (encoded characters)",
    "has_obfuscation": "Has encoded characters",
    "is_https": "Uses https",
    "has_www": "Starts with www.",
    "has_port": "Has a port number",
    "entropy": "Randomness of characters (entropy)",
    "longest_digit_run": "Longest run of digits",
    "num_suspicious_words": "Suspicious words (login, verify, ...)",
    "is_shortener": "Is a link shortener",
    "common_tld": "Ends in .com/.org/.net/.edu/.gov",
}


def normalize_url(url):
    """Strip spaces. If no http(s):// was typed, assume https://."""
    url = str(url).strip()
    assumed = False
    if "://" not in url:
        url = "https://" + url
        assumed = True
    return url, assumed


def split_url(url):
    """Split a URL string into scheme, host, port and the rest (path + query)."""
    if "://" in url:
        scheme, rest = url.split("://", 1)
    else:
        scheme, rest = "", url
    m = re.search(r"[/?#]", rest)
    if m:
        netloc, after = rest[:m.start()], rest[m.start():]
    else:
        netloc, after = rest, ""
    host = netloc.split("@")[-1]
    port = ""
    mp = re.search(r":(\d+)$", host)
    if mp:
        port = mp.group(1)
        host = host[:mp.start()]
    return scheme.lower(), host.lower(), port, after


def entropy_of(text):
    if len(text) == 0:
        return 0.0
    total = 0.0
    for ch in set(text):
        p = text.count(ch) / len(text)
        total -= p * math.log2(p)
    return total


def url_features(url):
    """Return a dict with one number for each name in FEATURE_NAMES."""
    url = str(url).strip()
    n = max(len(url), 1)
    scheme, host, port, after = split_url(url)

    labels = host.split(".")
    is_ip = 1 if re.match(r"^\d{1,3}(\.\d{1,3}){3}$", host) else 0
    tld = labels[-1] if (len(labels) > 1 and not is_ip) else ""

    path_part = re.split(r"[?#]", after)[0]
    query = after.split("?", 1)[1].split("#")[0] if "?" in after else ""

    letters = sum(1 for c in url if c.isascii() and c.isalpha())
    digits = sum(1 for c in url if c.isdigit())
    other_special = sum(1 for c in url if not c.isalnum() and c not in "=?&")
    digit_runs = re.findall(r"\d+", url)
    lower = url.lower()

    f = {
        "url_length": len(url),
        "domain_length": len(host),
        "is_ip": is_ip,
        "tld_length": len(tld),
        "num_subdomains": 0 if is_ip else max(len(labels) - 2, 0),
        "num_dots_in_host": host.count("."),
        "num_hyphens_in_host": host.count("-"),
        "num_digits_in_host": sum(1 for c in host if c.isdigit()),
        "longest_host_label": max(len(x) for x in labels),
        "num_letters": letters,
        "letter_ratio": letters / n,
        "num_digits": digits,
        "digit_ratio": digits / n,
        "num_equals": url.count("="),
        "num_qmark": url.count("?"),
        "num_ampersand": url.count("&"),
        "num_at": url.count("@"),
        "num_other_special": other_special,
        "special_ratio": (len(url) - letters - digits) / n,
        "num_slashes": url.count("/"),
        "path_length": len(path_part),
        "query_length": len(query),
        "has_query": 1 if query else 0,
        "num_percent": url.count("%"),
        "has_obfuscation": 1 if "%" in url else 0,
        "is_https": 1 if scheme == "https" else 0,
        "has_www": 1 if host.startswith("www.") else 0,
        "has_port": 1 if port else 0,
        "entropy": entropy_of(url),
        "longest_digit_run": max((len(x) for x in digit_runs), default=0),
        "num_suspicious_words": sum(lower.count(w) for w in SUSPICIOUS_WORDS),
        "is_shortener": 1 if host in SHORTENERS else 0,
        "common_tld": 1 if tld in COMMON_TLDS else 0,
    }
    return {k: float(v) for k, v in f.items()}


def features_table(urls):
    """Many URLs -> a DataFrame with the columns in FEATURE_NAMES."""
    rows = [url_features(u) for u in urls]
    return pd.DataFrame(rows, columns=FEATURE_NAMES)


def strip_scheme(url):
    """Remove 'http://' or 'https://' (used to test how much the scheme matters)."""
    return re.sub(r"^[a-zA-Z]+://", "", str(url))


# ---------- scoring with the saved bundle ----------
# bundle = {"use": "features" | "tfidf" | "both", "feature_model": ..., "text_model": ...,
#           "legit_median": {...}}

def predict_scores(urls, bundle):
    """Risk score between 0 and 1 for each URL (1 = very likely phishing)."""
    urls = [str(u) for u in urls]
    use = bundle["use"]
    parts = []
    if use in ("features", "both"):
        parts.append(bundle["feature_model"].predict_proba(features_table(urls))[:, 1])
    if use in ("tfidf", "both"):
        parts.append(bundle["text_model"].predict_proba(urls)[:, 1])
    return np.mean(parts, axis=0)


def _log_odds(p):
    p = np.clip(p, 1e-9, 1 - 1e-9)
    return np.log(p / (1 - p))


def explain_features(url, bundle, n_perm=40, seed=0):
    """Which URL traits push the feature model's score up or down?

    Sampled Shapley values in log-odds units. We start from a "typical legitimate URL"
    (the median legitimate value of every feature) and switch the features to this URL's
    values one at a time, in random order, 40 times. A feature's effect is the average
    change in log-odds when it is switched. The effects add up to (URL log-odds minus
    typical-legitimate log-odds), so credit is shared between redundant features.
    (The old one-feature-at-a-time what-if showed ~0 for everything when several
    features carried the same signal, so it could not explain saturated scores.)
    Positive = pushes towards phishing. Still an approximation (sampled)."""
    model = bundle["feature_model"]
    rng = np.random.RandomState(seed)
    x = features_table([url]).iloc[0].values.astype(float)
    x0 = np.array([bundle["legit_median"][n] for n in FEATURE_NAMES], dtype=float)
    n_feat = len(FEATURE_NAMES)
    rows, orders = [], []
    for _ in range(n_perm):
        order = rng.permutation(n_feat)
        cur = x0.copy()
        rows.append(cur.copy())
        for j in order:
            cur[j] = x[j]
            rows.append(cur.copy())
        orders.append(order)
    probs = model.predict_proba(pd.DataFrame(rows, columns=FEATURE_NAMES))[:, 1]
    margin = _log_odds(probs).reshape(n_perm, n_feat + 1)
    effect = np.zeros(n_feat)
    for k, order in enumerate(orders):
        effect[order] += np.diff(margin[k])
    effect /= n_perm
    out = pd.DataFrame({
        "feature": FEATURE_NAMES,
        "meaning": [FEATURE_TEXT[n] for n in FEATURE_NAMES],
        "value": [round(float(x[i]), 3) for i in range(n_feat)],
        "typical_legit_value": [round(float(x0[i]), 3) for i in range(n_feat)],
        "effect_on_score": effect,
    })
    return out.sort_values("effect_on_score", ascending=False).reset_index(drop=True)


def template_notes(url):
    """Plain-English notes when a URL does not look like the legitimate URLs the model
    was trained on. In PhiUSIIL every legitimate URL has the form https://www.<name>
    with nothing after the name, so the score on other shapes is unreliable."""
    scheme, host, port, after = split_url(url)
    notes = []
    if scheme != "https":
        notes.append("It does not use https. In the training data every legitimate URL used https.")
    if not host.startswith("www."):
        notes.append("It does not start with www. In the training data every legitimate URL did.")
    if after.strip("/") != "" or "?" in after:
        notes.append("It has a path or query after the domain. In the training data legitimate URLs "
                     "were bare home pages, so deep links (a GitHub repo, a Wikipedia article, a "
                     "product page) are scored as if they were phishing.")
    elif after == "/":
        notes.append("It ends with '/'. In the training data no legitimate URL did.")
    return notes


def explain_text(url, bundle, top_n=5):
    """Character pieces of the URL that push the text model towards 'phishing'."""
    pipe = bundle["text_model"]
    vec = pipe.named_steps["tfidf"]
    lr = pipe.named_steps["lr"]
    x = vec.transform([url]).tocoo()
    names = vec.get_feature_names_out()
    contrib = x.data * lr.coef_[0][x.col]
    order = np.argsort(-contrib)[:top_n]
    return [(names[x.col[i]], float(contrib[i])) for i in order if contrib[i] > 0]


# ---------- overview, verdict and similar training URLs (added for the app) ----------

def verdict_from_score(score, high=0.7, medium=0.3):
    """Turn a risk score into one of three words."""
    if score >= high:
        return "Phishing"
    if score >= medium:
        return "Suspicious"
    return "Legitimate"


def url_parts(url):
    """Break a URL into the pieces a person can read."""
    scheme, host, port, after = split_url(str(url).strip())
    labels = host.split(".")
    is_ip = bool(re.match(r"^\d{1,3}(\.\d{1,3}){3}$", host))
    tld = labels[-1] if (len(labels) > 1 and not is_ip) else ""
    subdomains = labels[:-2] if (len(labels) > 2 and not is_ip) else []
    main_domain = ".".join(labels[-2:]) if (len(labels) >= 2 and not is_ip) else host
    path = re.split(r"[?#]", after)[0]
    query = after.split("?", 1)[1].split("#")[0] if "?" in after else ""
    return {"scheme": scheme, "host": host, "main_domain": main_domain,
            "subdomains": subdomains, "tld": tld, "is_ip": is_ip,
            "port": port, "path": path, "query": query}


def url_red_flags(url):
    """Plain-English observations read straight from the URL text (not from the model).
    Returns (flags, good_signs): two lists of sentences."""
    url = str(url).strip()
    p = url_parts(url)
    lower = url.lower()
    flags, good = [], []

    if p["is_ip"]:
        flags.append("The address is a raw IP number, not a normal website name.")
    if p["scheme"] == "http":
        flags.append("It uses http, not https, so the connection is not encrypted.")
    elif p["scheme"] == "https":
        good.append("It uses https (note: many phishing sites use https too).")
    if len(p["subdomains"]) >= 3:
        flags.append(f"It has {len(p['subdomains'])} sub-domains in front of the main domain "
                     f"({p['main_domain']}). Long chains are used to hide the real domain.")
    if p["host"].count("-") >= 2:
        flags.append("The domain contains several hyphens.")
    if "@" in url:
        flags.append("It contains an '@' sign, which can hide the real destination.")
    if p["host"] in SHORTENERS:
        flags.append("It is a link shortener, so the real destination is hidden.")
    words = [w for w in SUSPICIOUS_WORDS if w in lower]
    if words:
        flags.append("It contains words often used in phishing: " + ", ".join(words[:6]) + ".")
    if len(url) > 100:
        flags.append(f"It is very long ({len(url)} characters).")
    if "%" in url:
        flags.append("It contains encoded characters (%), sometimes used to disguise text.")
    if re.search(r"\d{6,}", url):
        flags.append("It contains a long run of digits.")
    if p["tld"] and p["tld"] not in COMMON_TLDS:
        flags.append(f"The ending is .{p['tld']}, which is less common than .com/.org/.net/.edu/.gov.")
    elif p["tld"]:
        good.append(f"The ending is a common one (.{p['tld']}).")
    if p["host"].startswith("www.") and not words and not p["is_ip"]:
        good.append("The domain starts with www. and has no suspicious words.")
    if len(url) <= 40 and not p["query"]:
        good.append("It is short and has no query part.")
    return flags, good


def overview_sentence(verdict, score, flags, similar=None, exact=None):
    """One short paragraph that summarises the result."""
    pct = f"{score * 100:.1f}/100"
    if verdict == "Phishing":
        text = f"PhishGuard rates this URL as likely phishing (risk score {pct})."
    elif verdict == "Suspicious":
        text = f"PhishGuard finds this URL suspicious (risk score {pct}). Be careful."
    else:
        text = f"PhishGuard rates this URL as likely legitimate (risk score {pct})."
    if flags:
        text += f" It stands out because {len(flags)} thing(s) in the URL look risky."
    else:
        text += " Nothing in the URL text looks obviously risky."
    if exact is not None:
        text += f" This exact URL is in the training data, labelled {exact}."
    elif similar is not None and len(similar) > 0:
        n_ph = int((similar["label"] == "phishing").sum())
        text += f" {n_ph} of the {len(similar)} most similar training URLs are phishing."
    return text


def build_reference_matrix(bundle, reference_urls):
    """TF-IDF vectors of the reference URLs (uses the vectoriser of the saved text model)."""
    vec = bundle["text_model"].named_steps["tfidf"]
    return vec.transform([str(u) for u in reference_urls])


def nearest_training_urls(url, bundle, reference, ref_matrix, k=5):
    """The k training URLs whose character patterns are closest to this URL.
    This is a similarity view. The models do not look up a single training URL,
    they learn patterns, so this shows evidence and not the exact cause of the score."""
    vec = bundle["text_model"].named_steps["tfidf"]
    q = vec.transform([str(url)])
    sims = (ref_matrix @ q.T).toarray().ravel()
    k = int(min(k, len(sims)))
    top = np.argpartition(-sims, k - 1)[:k]
    top = top[np.argsort(-sims[top])]
    return pd.DataFrame({
        "training_url": reference["URL"].iloc[top].astype(str).values,
        "label": reference["is_phish"].iloc[top].map({1: "phishing", 0: "legitimate"}).values,
        "similarity": np.round(sims[top], 3),
    })


def exact_training_label(url, lookup):
    """'phishing' / 'legitimate' if this exact URL is in the training data, else None.
    lookup is a dict {url: is_phish}."""
    for candidate in {str(url).strip(), str(url).strip().rstrip("/")}:
        if candidate in lookup:
            return "phishing" if int(lookup[candidate]) == 1 else "legitimate"
    return None
