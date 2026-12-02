"""Central configuration for the PhishGuard project.

Every experiment reads its constants from here so that column lists, seeds and
file paths cannot drift between notebooks, the training pipeline and the app.
"""
from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
DATA_SPLITS = ROOT / "data" / "splits"
MODELS = ROOT / "models"
RESULTS = ROOT / "results"
FIGURES = RESULTS / "figures"
METRICS = RESULTS / "metrics"
RQ_DIR = RESULTS / "research_questions"
TABLES = RESULTS / "tables"
REPORTS = RESULTS / "reports"
for _p in (DATA_PROCESSED, DATA_SPLITS, MODELS, FIGURES, METRICS, RQ_DIR, TABLES, REPORTS):
    _p.mkdir(parents=True, exist_ok=True)

RAW_CSV = DATA_RAW / "PhiUSIIL_Phishing_URL_Dataset.csv"
CLEAN_PARQUET = DATA_PROCESSED / "phiusil_clean.parquet"
CLEAN_CSV_GZ = DATA_PROCESSED / "phiusil_clean.csv.gz"
STRING_FEATURES_PARQUET = DATA_PROCESSED / "url_string_features.parquet"
SPLIT_INDICES = DATA_SPLITS / "split_indices.csv"
GROUP_SPLIT_INDICES = DATA_SPLITS / "group_split_indices.csv"
TRAIN_PARQUET = DATA_SPLITS / "train.parquet"
VAL_PARQUET = DATA_SPLITS / "val.parquet"
TEST_PARQUET = DATA_SPLITS / "test.parquet"

FINAL_MODEL = MODELS / "final_model.joblib"
MODEL_METADATA = MODELS / "model_metadata.json"
FEATURE_CONFIG = MODELS / "feature_config.json"
THRESHOLD_JSON = MODELS / "threshold.json"
EXPLAIN_BASELINE = MODELS / "explain_baseline.json"

# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------
SEED = 42
TRAIN_FRAC = 0.70
VAL_FRAC = 0.15
TEST_FRAC = 0.15
N_FOLDS = 5

# The official target in PhiUSIIL is 1 = legitimate, 0 = phishing.
# We keep that column untouched and derive an explicit modelling target.
LEGIT_LABEL = 1
PHISH_LABEL = 0
TARGET = "is_phishing"          # 1 = phishing, 0 = legitimate (derived, documented)

# ---------------------------------------------------------------------------
# Feature groups (official PhiUSIIL numeric columns)
# ---------------------------------------------------------------------------
# 50 numeric predictors in the original file.
FULL_FEATURES = [
    "URLLength", "DomainLength", "IsDomainIP", "URLSimilarityIndex",
    "CharContinuationRate", "TLDLegitimateProb", "URLCharProb", "TLDLength",
    "NoOfSubDomain", "HasObfuscation", "NoOfObfuscatedChar", "ObfuscationRatio",
    "NoOfLettersInURL", "LetterRatioInURL", "NoOfDegitsInURL", "DegitRatioInURL",
    "NoOfEqualsInURL", "NoOfQMarkInURL", "NoOfAmpersandInURL",
    "NoOfOtherSpecialCharsInURL", "SpacialCharRatioInURL", "IsHTTPS",
    "LineOfCode", "LargestLineLength", "HasTitle", "DomainTitleMatchScore",
    "URLTitleMatchScore", "HasFavicon", "Robots", "IsResponsive",
    "NoOfURLRedirect", "NoOfSelfRedirect", "HasDescription", "NoOfPopup",
    "NoOfiFrame", "HasExternalFormSubmit", "HasSocialNet", "HasSubmitButton",
    "HasHiddenFields", "HasPasswordField", "Bank", "Pay", "Crypto",
    "HasCopyrightInfo", "NoOfImage", "NoOfCSS", "NoOfJS", "NoOfSelfRef",
    "NoOfEmptyRef", "NoOfExternalRef",
]

# Features our leakage audit flags as shortcut / page-derived signals.
LEAKAGE_SUSPECTS = [
    "URLSimilarityIndex", "LineOfCode", "NoOfExternalRef", "NoOfImage",
    "NoOfJS", "NoOfSelfRef", "NoOfCSS",
]

LEAKAGE_CONTROLLED_FEATURES = [f for f in FULL_FEATURES if f not in LEAKAGE_SUSPECTS]

# The 19 columns in PhiUSIIL that can be derived from the URL string alone
# (no page visit).  This is the exact set used by the team's earlier work.
DATASET_URL_FEATURES = [
    "URLLength", "DomainLength", "IsDomainIP", "TLDLength", "NoOfSubDomain",
    "HasObfuscation", "NoOfObfuscatedChar", "ObfuscationRatio",
    "NoOfLettersInURL", "LetterRatioInURL", "NoOfDegitsInURL", "DegitRatioInURL",
    "NoOfEqualsInURL", "NoOfQMarkInURL", "NoOfAmpersandInURL",
    "NoOfOtherSpecialCharsInURL", "SpacialCharRatioInURL", "IsHTTPS",
    "CharContinuationRate",
]
DATASET_URL_FEATURES_NO_HTTPS = [f for f in DATASET_URL_FEATURES if f != "IsHTTPS"]
PAGE_CONTENT_FEATURES = [f for f in LEAKAGE_CONTROLLED_FEATURES
                         if f not in DATASET_URL_FEATURES]

# Hand-crafted features computed from the raw URL text in this repository.
# They are the only inputs the deployed app needs, so it never visits a URL.
STRING_FEATURES = [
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
STRING_FEATURES_NO_HTTPS = [f for f in STRING_FEATURES if f != "is_https"]

# Model comparison / tuning settings.  Large-model experiments use a
# stratified training sample; the final deployed model is refit on all data.
CV_SAMPLE = 50_000
SVM_SAMPLE = 10_000
GB_SAMPLE = 30_000
COMBINED_SAMPLE = 30_000
RF_TREES = 300

# Operating threshold policy: choose the validation threshold that maximises
# F2 (recall weighted twice as heavily as precision) for the phishing class.
BETA_FOR_THRESHOLD = 2.0
