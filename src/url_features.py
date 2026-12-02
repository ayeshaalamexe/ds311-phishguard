"""Canonical URL-string feature extraction for PhishGuard.

SAFETY: every function in this module treats the URL as untrusted text.  Nothing
here resolves DNS, opens a socket, follows a redirect, or renders a link.

The deployed model only uses the 45 features returned by :func:`url_features`;
all of them can be computed offline from the characters a user pasted.
"""
from __future__ import annotations

import ipaddress
import math
import re
from urllib.parse import urlsplit

import numpy as np
import pandas as pd

COMMON_TLDS = {"com", "org", "net", "edu", "gov"}
SHORTENERS = {
    "bit.ly", "tinyurl.com", "t.co", "goo.gl", "ow.ly", "is.gd", "buff.ly",
    "cutt.ly", "rebrand.ly", "shorturl.at", "tiny.cc", "lnkd.in", "rb.gy",
    "s.id", "v.gd", "qr.ae", "adf.ly",
}
SUSPICIOUS_WORDS = [
    "login", "signin", "sign-in", "verify", "verification", "secure",
    "security", "account", "update", "confirm", "password", "passwd",
    "bank", "banking", "paypal", "wallet", "webscr", "billing", "invoice",
    "free", "bonus", "gift", "prize", "unlock", "support", "recovery",
    "alert", "suspend", "limited", "urgent",
]
BRAND_TOKENS = [
    "paypal", "apple", "microsoft", "google", "amazon", "facebook",
    "instagram", "whatsapp", "netflix", "linkedin", "twitter", "dropbox",
    "adobe", "icloud", "outlook", "office365", "binance", "coinbase",
    "metamask", "steam", "spotify", "bank", "visa", "mastercard",
]
# Common multi-label public suffixes, used for domain grouping.  This is a
# deliberately small heuristic, not a full Public Suffix List.
MULTI_SUFFIXES = {
    "co.uk", "org.uk", "ac.uk", "gov.uk", "com.au", "net.au", "org.au",
    "co.jp", "or.jp", "ne.jp", "com.br", "com.cn", "com.hk", "com.sg",
    "com.pk", "com.tr", "com.mx", "com.ar", "co.in", "co.za", "co.nz",
    "co.kr", "com.ua", "com.ru", "com.pl", "com.tw", "co.id", "com.my",
    "com.ph", "com.vn", "com.sa", "com.eg", "com.ng", "com.pe", "com.co",
}

FEATURE_NAMES = [
    "url_length", "domain_length", "is_ip", "tld_length", "num_subdomains",
    "num_dots_in_host", "num_hyphens_in_host", "num_digits_in_host",
    "longest_host_label", "num_letters", "letter_ratio", "num_digits",
    "digit_ratio", "num_equals", "num_qmark", "num_ampersand", "num_at",
    "num_other_special", "special_ratio", "num_slashes", "path_length",
    "query_length", "has_query", "num_percent", "has_obfuscation", "is_https",
    "has_www", "has_port", "entropy", "longest_digit_run",
    "num_suspicious_words", "is_shortener", "common_tld", "has_path",
    "has_trailing_slash", "num_hash", "num_underscore", "host_entropy",
    "num_hyphens", "brand_in_subdomain_or_path", "has_punycode", "path_depth",
    "query_params", "num_tokens", "longest_token_length",
]

FEATURE_TEXT = {
    "url_length": "URL length",
    "domain_length": "Domain length",
    "is_ip": "Domain is an IP address",
    "tld_length": "Length of the ending (TLD)",
    "num_subdomains": "Number of sub-domains",
    "num_dots_in_host": "Dots in the domain",
    "num_hyphens_in_host": "Hyphens in the domain",
    "num_digits_in_host": "Digits in the domain",
    "longest_host_label": "Longest domain label",
    "num_letters": "Number of letters",
    "letter_ratio": "Share of letters",
    "num_digits": "Number of digits",
    "digit_ratio": "Share of digits",
    "num_equals": "Number of '=' signs",
    "num_qmark": "Number of '?' signs",
    "num_ampersand": "Number of '&' signs",
    "num_at": "Number of '@' signs",
    "num_other_special": "Other special characters",
    "special_ratio": "Share of special characters",
    "num_slashes": "Number of '/' signs",
    "path_length": "Path length",
    "query_length": "Query length",
    "has_query": "Has a query part",
    "num_percent": "Number of '%' encodings",
    "has_obfuscation": "Has percent-encoding",
    "is_https": "Uses HTTPS",
    "has_www": "Host starts with www.",
    "has_port": "Has an explicit port",
    "entropy": "Character randomness (entropy)",
    "longest_digit_run": "Longest run of digits",
    "num_suspicious_words": "Suspicious words (login, verify, ...)",
    "is_shortener": "Known link shortener",
    "common_tld": "Common TLD (.com/.org/.net/.edu/.gov)",
    "has_path": "Has a path after the domain",
    "has_trailing_slash": "Ends with '/'",
    "num_hash": "Number of '#' signs",
    "num_underscore": "Number of underscores",
    "host_entropy": "Randomness of the host name",
    "num_hyphens": "Hyphens anywhere in the URL",
    "brand_in_subdomain_or_path": "Brand name outside the registered domain",
    "has_punycode": "Uses punycode or non-ASCII characters",
    "path_depth": "Number of path segments",
    "query_params": "Number of query parameters",
    "num_tokens": "Number of word-like tokens",
    "longest_token_length": "Longest word-like token",
}


def _entropy(text: str) -> float:
    if not text:
        return 0.0
    counts = {}
    for ch in text:
        counts[ch] = counts.get(ch, 0) + 1
    n = float(len(text))
    return float(-sum((c / n) * math.log2(c / n) for c in counts.values()))


def normalize_url(url: object) -> tuple[str, bool]:
    """Strip whitespace and assume https:// when no scheme was supplied."""
    text = str(url).strip()
    assumed = False
    if text and "://" not in text:
        text = "https://" + text
        assumed = True
    return text, assumed


def strip_control_chars(text: str) -> str:
    """Remove NUL / control characters that can break parsers or displays."""
    return "".join(ch for ch in text if ch == "\t" or ord(ch) >= 32)


def split_url(url: str) -> dict:
    """Parse a URL into parts without making any network request."""
    text = strip_control_chars(str(url).strip())
    try:
        parts = urlsplit(text)
    except ValueError:
        parts = None
    if parts is None:
        return {"scheme": "", "host": "", "port": "", "path": "", "query": "",
                "fragment": "", "userinfo": ""}
    host = (parts.hostname or "").lower().strip(".")
    port = ""
    try:
        port = str(parts.port or "")
    except ValueError:
        port = ""
    return {
        "scheme": (parts.scheme or "").lower(),
        "host": host,
        "port": port,
        "path": parts.path or "",
        "query": parts.query or "",
        "fragment": parts.fragment or "",
        "userinfo": parts.username or "",
    }


def is_ip_host(host: str) -> bool:
    if not host:
        return False
    candidate = host.strip("[]")
    try:
        ipaddress.ip_address(candidate)
        return True
    except ValueError:
        return False


def registered_domain(host: str) -> str:
    """Best-effort registrable domain (e.g. news.bbc.co.uk -> bbc.co.uk)."""
    host = (host or "").lower().strip(".")
    if not host or is_ip_host(host):
        return host
    labels = host.split(".")
    if len(labels) <= 2:
        return host
    last_two = ".".join(labels[-2:])
    if last_two in MULTI_SUFFIXES and len(labels) >= 3:
        return ".".join(labels[-3:])
    return last_two


def _tokenise(text: str) -> list[str]:
    return [t for t in re.split(r"[^a-z0-9]+", text.lower()) if t]


def url_features(url: object) -> dict[str, float]:
    """Compute all 45 hand-crafted features for one URL string."""
    text = strip_control_chars(str(url).strip())
    parts = split_url(text)
    scheme, host = parts["scheme"], parts["host"]
    path, query = parts["path"], parts["query"]
    n = max(len(text), 1)

    labels = [x for x in host.split(".") if x]
    ip = is_ip_host(host)
    tld = labels[-1] if (len(labels) > 1 and not ip) else ""
    reg = registered_domain(host)
    reg_labels = set(reg.split(".")) if reg else set()

    letters = sum(1 for c in text if c.isascii() and c.isalpha())
    digits = sum(1 for c in text if c.isdigit())
    other_special = sum(1 for c in text if not c.isalnum() and c not in "=?&")
    digit_runs = re.findall(r"\d+", text)
    lower = text.lower()
    tokens = _tokenise(text)

    path_segments = [x for x in path.split("/") if x]
    params = [p for p in query.split("&") if p]
    brand_outside = 0
    host_without_reg = ".".join(x for x in labels if x not in reg_labels)
    for brand in BRAND_TOKENS:
        if brand in lower and brand not in reg and (brand in path.lower() or brand in host_without_reg):
            brand_outside = 1
            break

    f = {
        "url_length": len(text),
        "domain_length": len(host),
        "is_ip": int(ip),
        "tld_length": len(tld),
        "num_subdomains": 0 if ip else max(len(labels) - 2, 0),
        "num_dots_in_host": host.count("."),
        "num_hyphens_in_host": host.count("-"),
        "num_digits_in_host": sum(1 for c in host if c.isdigit()),
        "longest_host_label": max((len(x) for x in labels), default=0),
        "num_letters": letters,
        "letter_ratio": letters / n,
        "num_digits": digits,
        "digit_ratio": digits / n,
        "num_equals": text.count("="),
        "num_qmark": text.count("?"),
        "num_ampersand": text.count("&"),
        "num_at": text.count("@"),
        "num_other_special": other_special,
        "special_ratio": (len(text) - letters - digits) / n,
        "num_slashes": text.count("/"),
        "path_length": len(path),
        "query_length": len(query),
        "has_query": int(bool(query)),
        "num_percent": text.count("%"),
        "has_obfuscation": int("%" in text),
        "is_https": int(scheme == "https"),
        "has_www": int(host.startswith("www.")),
        "has_port": int(bool(parts["port"])),
        "entropy": _entropy(text),
        "longest_digit_run": max((len(x) for x in digit_runs), default=0),
        "num_suspicious_words": sum(lower.count(w) for w in SUSPICIOUS_WORDS),
        "is_shortener": int(reg in SHORTENERS),
        "common_tld": int(tld in COMMON_TLDS),
        "has_path": int(bool(path_segments)),
        "has_trailing_slash": int(path.endswith("/") and path != ""),
        "num_hash": text.count("#"),
        "num_underscore": text.count("_"),
        "host_entropy": _entropy(host),
        "num_hyphens": text.count("-"),
        "brand_in_subdomain_or_path": brand_outside,
        "has_punycode": int("xn--" in host or any(ord(c) > 127 for c in host)),
        "path_depth": len(path_segments),
        "query_params": len(params),
        "num_tokens": len(tokens),
        "longest_token_length": max((len(t) for t in tokens), default=0),
    }
    return {k: float(f[k]) for k in FEATURE_NAMES}


def features_table(urls) -> pd.DataFrame:
    rows = [url_features(u) for u in urls]
    return pd.DataFrame(rows, columns=FEATURE_NAMES)


def batch_features(urls, show_progress: bool = False, chunk_size: int = 20_000) -> pd.DataFrame:
    """Memory-friendly extraction for the full 235k-row dataset."""
    frames = []
    urls = list(urls)
    total = len(urls)
    for start in range(0, total, chunk_size):
        chunk = urls[start:start + chunk_size]
        frames.append(features_table(chunk))
        if show_progress:
            done = min(start + chunk_size, total)
            print(f"  URL features: {done:,}/{total:,} ({100 * done / max(total, 1):.1f}%)", flush=True)
    if not frames:
        return pd.DataFrame(columns=FEATURE_NAMES)
    out = pd.concat(frames, ignore_index=True)
    out.index = pd.RangeIndex(total)
    return out


def validate_url_input(raw: object) -> tuple[bool, str, str]:
    """Validate user input for the app. Returns (ok, normalised_url, reason)."""
    if raw is None:
        return False, "", "No URL was supplied."
    text = str(raw)
    if not text.strip():
        return False, "", "Please paste a URL first."
    if len(text) > 4096:
        return False, "", "The URL is longer than 4,096 characters."
    if any(ord(ch) < 32 for ch in text):
        return False, "", "The URL contains control characters."
    # Reject dangerous explicit schemes before the "assume https" convenience.
    explicit = re.match(r"^([A-Za-z][A-Za-z0-9+.-]*):", text)
    if explicit and explicit.group(1).lower() in {
        "javascript", "data", "file", "vbscript", "mailto", "ftp", "about", "blob",
    }:
        return False, text, (f"Unsupported scheme '{explicit.group(1).lower()}'. "
                             "Only http and https are analysed.")
    normalised, assumed = normalize_url(text)
    parts = split_url(normalised)
    scheme = parts["scheme"]
    if scheme not in ("http", "https"):
        return False, normalised, f"Unsupported scheme '{scheme or 'none'}'. Only http and https are analysed."
    host = parts["host"]
    if not host:
        return False, normalised, "The URL has no host name."
    if " " in host or "." not in host and not is_ip_host(host):
        return False, normalised, "The host name does not look valid."
    if host.startswith(".") or host.endswith(".") or ".." in host:
        return False, normalised, "The host name contains empty labels."
    return True, normalised, ("No http:// or https:// was typed, so https:// was assumed."
                              if assumed else "")
