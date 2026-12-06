# PhishGuard: Streamlit app (Product Lead: Hassaan)
# The app only reads the URL as TEXT. It never opens or visits a URL.
import json
import sys
from datetime import datetime
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

BASE = Path(__file__).parent          # the product/ folder
ROOT = BASE.parent                    # the repo folder (has results/ from the Mining Lead)
sys.path.insert(0, str(BASE))

from url_features import (FEATURE_NAMES, FEATURE_TEXT, normalize_url, url_features,
                          predict_scores, explain_features, explain_text, template_notes,
                          verdict_from_score, url_parts, url_red_flags, overview_sentence,
                          build_reference_matrix, nearest_training_urls, exact_training_label)

st.set_page_config(page_title="PhishGuard", page_icon="🛡️", layout="wide")

LOG_PATH = BASE / "data" / "check_log.csv"          # saved history of checked URLs
LOG_COLUMNS = ["time", "url", "score", "verdict"]
REFERENCE_PATH = BASE / "data" / "reference_urls.csv"       # sample of training URLs (for similarity)
TRAINING_PATH = BASE / "data" / "training_urls.csv.gz"      # all training URLs (for exact match)


# ------------------------------------------------------------------ helpers
@st.cache_resource
def load_bundle():
    return joblib.load(BASE / "models" / "phishguard_bundle.joblib")


@st.cache_data
def load_csv(path):
    return pd.read_csv(path)


@st.cache_resource
def load_thresholds():
    """Alert thresholds saved by the notebook (config.json). Falls back to 0.7 / 0.3."""
    try:
        cfg = json.load(open(BASE / "models" / "config.json"))
        return float(cfg.get("threshold_high", 0.7)), float(cfg.get("threshold_medium", 0.3))
    except (OSError, ValueError):
        return 0.7, 0.3


@st.cache_resource
def load_reference(_bundle):
    """Reference training URLs + their TF-IDF vectors, and a lookup of ALL training URLs."""
    reference, ref_matrix, lookup = None, None, {}
    if REFERENCE_PATH.exists():
        reference = pd.read_csv(REFERENCE_PATH)
        ref_matrix = build_reference_matrix(_bundle, reference["URL"])
    if TRAINING_PATH.exists():
        full = pd.read_csv(TRAINING_PATH)
        lookup = dict(zip(full["URL"].astype(str), full["is_phish"].astype(int)))
    return reference, ref_matrix, lookup


def show_csv_if_exists(path, title):
    if Path(path).exists():
        st.subheader(title)
        st.dataframe(load_csv(path), hide_index=True)


def show_image_if_exists(path, caption):
    if Path(path).exists():
        st.image(str(path), caption=caption)


# ----- history ("memory"): session list + optional saved file -----
def read_saved_log():
    if LOG_PATH.exists():
        try:
            return pd.read_csv(LOG_PATH)
        except Exception:
            return pd.DataFrame(columns=LOG_COLUMNS)
    return pd.DataFrame(columns=LOG_COLUMNS)


def save_to_log(record):
    try:
        new_file = not LOG_PATH.exists()
        pd.DataFrame([record], columns=LOG_COLUMNS).to_csv(
            LOG_PATH, mode="a", header=new_file, index=False)
    except OSError:
        st.sidebar.warning("Could not write the history file. Only this session is remembered.")


def clear_history():
    st.session_state["history"] = []
    if LOG_PATH.exists():
        try:
            LOG_PATH.unlink()
        except OSError:
            pass


bundle = load_bundle()
THR_HIGH, THR_MED = load_thresholds()
reference, ref_matrix, training_lookup = load_reference(bundle)
st.session_state.setdefault("history", [])

# ------------------------------------------------------------------ research questions
# EDIT THIS LIST: replace the wording with the exact research questions from your proposal / report.
# "tables" are (path, title) pairs shown under the answer if the file exists.
RESEARCH_QUESTIONS = [
    {
        "question": "RQ1: How many URL features are really needed to detect phishing?",
        "how": "Features were ranked with three methods (mutual information, chi-square and random "
               "forest importance). Then a random forest was trained on the top k features for "
               "different k, for all features and for URL-only features, and scored with 5-fold cross-validation.",
        "answer": "Look at the curve: the score stops improving after a small number of features, "
                  "so a short list of URL traits is enough. The exact numbers are in the table.",
        "tables": [(ROOT / "results" / "topk_curve.csv", "Score by number of features (Mining Lead)"),
                   (ROOT / "results" / "feature_ranking.csv", "Feature ranking (Mining Lead)")],
        "images": [(ROOT / "results" / "topk_curve.png", "How many features are needed")],
    },
    {
        "question": "RQ2: Which model detects phishing best, and what mistakes does it make?",
        "how": "Decision tree, naive Bayes, random forest and gradient boosting were compared on several "
               "feature sets, and two URL-text models (hand-made features, and TF-IDF on characters) "
               "were added. Metrics: ROC-AUC, phishing recall, missed phishing and false alarms per 1000 URLs.",
        "answer": "Tree-based models (random forest, gradient boosting) are compared with the simple baselines "
                  "in the tables. Read 'missed phishing per 1000' and 'false alarms per 1000' to see the cost of each model.",
        "tables": [(ROOT / "results" / "model_comparison.csv", "Model comparison (Mining Lead)"),
                   (BASE / "results" / "url_model_comparison.csv", "URL-text models (Product Lead)")],
        "images": [(BASE / "results" / "confusion_roc_final.png", "Final model, out-of-fold predictions")],
    },
    {
        "question": "RQ3: Is the very high score real, or caused by data leakage and shortcuts?",
        "how": "Features that alone predict the label too well were removed. Cross-validation was repeated so that "
               "the same domain never appears in both train and test, and the URL shape (https, www, nothing after "
               "the name) was tested as a shortcut.",
        "answer": "Much of the very high score comes from the URL shape: in this dataset every legitimate URL has the form "
                  "https://www.name.tld. Other shapes are scored as risky even when harmless. See the tables.",
        "tables": [(ROOT / "results" / "leakage_check.csv", "Leakage check (Mining Lead)"),
                   (BASE / "results" / "shortcut_check.csv", "Shortcut check (Product Lead)"),
                   (BASE / "results" / "template_share.csv", "What a legitimate URL looks like in the data")],
        "images": [],
    },
    {
        "question": "RQ4: Do phishing URLs fall into different types?",
        "how": "K-means clustering on the URL-only features of phishing URLs. The number of groups was chosen with "
               "the silhouette score, and each group was described by its average values.",
        "answer": "Three loose groups were found (see the Cluster explorer tab). The groups overlap, so they are "
                  "tendencies and not sharp types.",
        "tables": [(ROOT / "results" / "cluster_profiles.csv", "Cluster profiles (Mining Lead)")],
        "images": [(ROOT / "results" / "clusters_pca.png", "Clusters in a 2D PCA view")],
    },
    {
        "question": "RQ5: Can phishers change their URLs to avoid detection, and where should the alert threshold be?",
        "how": "Phishing URLs were changed in simple ways (for example forcing https or keeping only the home page) "
               "and re-scored. The alert threshold was varied to see how missed phishing and false alarms trade off.",
        "answer": "See how much the detection rate drops after each change, and how the threshold moves "
                  "missed phishing against false alarms. The app uses a high and a medium threshold.",
        "tables": [(BASE / "results" / "robustness_table.csv", "Robustness: URLs changed to evade the model"),
                   (BASE / "results" / "threshold_table.csv", "Choosing the alert threshold")],
        "images": [],
    },
]

st.title("🛡️ PhishGuard: Phishing URL Miner")
st.caption("Paste a URL to get a risk score. PhishGuard only reads the text of the URL. "
           "It never opens the link.")

tab1, tab_hist, tab2, tab3, tab_rq, tab4 = st.tabs(
    ["Check a URL", "History", "Dashboard", "Cluster explorer", "Research questions", "About"])

# ------------------------------------------------------------------ tab 1
with tab1:
    raw = st.text_input("URL to check", placeholder="https://example.com/login")
    go = st.button("Check URL")

    if go:
        if raw.strip() == "":
            st.warning("Please paste a URL first.")
        elif len(raw) > 2000:
            st.warning("That URL is too long (more than 2000 characters).")
        else:
            url, assumed = normalize_url(raw)
            if assumed:
                st.info("No http:// or https:// was typed, so https:// was assumed.")
            st.write("Checked text (not opened):")
            st.code(url, language=None)

            score = float(predict_scores([url], bundle)[0])
            verdict = verdict_from_score(score, THR_HIGH, THR_MED)

            # remember this check (session list + optional file)
            record = {"time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                      "url": url, "score": round(score, 4), "verdict": verdict}
            st.session_state["history"].append(record)
            if st.session_state.get("save_history", True):
                save_to_log(record)

            # ---------------- OVERVIEW ----------------
            st.header("Overview")
            if verdict == "Phishing":
                st.error(f"Likely PHISHING: score {score * 100:.1f} / 100. Do not enter passwords here.")
            elif verdict == "Suspicious":
                st.warning(f"SUSPICIOUS: score {score * 100:.1f} / 100. Be careful.")
            else:
                st.success(f"Likely LEGITIMATE: score {score * 100:.1f} / 100.")
            st.progress(min(max(score, 0.0), 1.0))

            c1, c2, c3 = st.columns(3)
            c1.metric("Verdict", verdict)
            c2.metric("Risk score", f"{score * 100:.1f} / 100")
            c3.metric("Alert levels", f"medium ≥ {THR_MED:.1f}, high ≥ {THR_HIGH:.1f}")

            flags, good = url_red_flags(url)
            exact = exact_training_label(url, training_lookup) if training_lookup else None
            similar = None
            if reference is not None and ref_matrix is not None:
                similar = nearest_training_urls(url, bundle, reference, ref_matrix, k=5)
            st.write(overview_sentence(verdict, score, flags, similar, exact))
            st.caption("The score is a model estimate, not a guarantee. A low score does not "
                       "prove that a site is safe.")

            left, right = st.columns(2)
            with left:
                st.write("**What stands out in the URL**")
                if flags:
                    for f in flags:
                        st.write("🔴 " + f)
                else:
                    st.write("Nothing obviously risky in the text.")
                for g in good:
                    st.write("🟢 " + g)
            with right:
                parts = url_parts(url)
                st.write("**The URL broken into parts**")
                st.dataframe(pd.DataFrame({
                    "part": ["Scheme", "Full domain", "Main domain", "Sub-domains", "Ending (TLD)",
                             "Path", "Query"],
                    "value": [parts["scheme"], parts["host"], parts["main_domain"],
                              ", ".join(parts["subdomains"]) or "(none)", parts["tld"] or "(none)",
                              parts["path"] or "(none)", parts["query"] or "(none)"]}),
                    hide_index=True)

            # ---------------- DETAILED EXPLANATION ----------------
            st.header("Detailed explanation")

            st.subheader("Which training URLs does it look like?")
            if exact is not None:
                st.info(f"This exact URL is in the training data and is labelled **{exact}**.")
            if similar is not None:
                n_ph = int((similar["label"] == "phishing").sum())
                st.write(f"**{n_ph} of the {len(similar)}** most similar training URLs are labelled phishing, "
                         f"{len(similar) - n_ph} legitimate.")
                st.dataframe(similar.rename(columns={"training_url": "similar training URL",
                                                     "label": "its label in the data"}),
                             hide_index=True)
                st.caption("Similarity is measured on character patterns (cosine similarity, 1 = identical). "
                           "The models do not copy the label of one URL. They learned patterns from all "
                           f"training URLs, so this is supporting evidence. The list is searched in a sample of "
                           f"{len(reference):,} training URLs.")
            elif exact is None:
                st.info("reference_urls.csv not found, so similar training URLs cannot be shown.")

            notes = template_notes(url)
            if notes:
                with st.expander("How much should you trust this score? (read this)", expanded=score >= THR_MED):
                    st.write("The training data (PhiUSIIL) has a very narrow idea of a legitimate URL: "
                             "**https://www.name.tld** and nothing else. This URL differs from that shape:")
                    for note in notes:
                        st.write("- " + note)
                    st.write("So a high score here can mean *'this does not look like a bare home page'* "
                             "and not *'this is phishing'*. See the Dashboard tab, 'Shortcut check'.")

            if bundle["use"] in ("features", "both"):
                st.subheader("URL traits behind the score")
                table = explain_features(url, bundle)
                table["effect_on_score"] = table["effect_on_score"].round(2)
                up = table[table["effect_on_score"] > 0.05].head(5)
                down = table[table["effect_on_score"] < -0.05].sort_values("effect_on_score").head(3)
                if len(up) > 0:
                    st.write("**Raise the risk:**")
                    st.dataframe(up[["meaning", "value", "typical_legit_value", "effect_on_score"]]
                                 .rename(columns={"meaning": "trait", "value": "this URL",
                                                  "typical_legit_value": "typical legitimate URL",
                                                  "effect_on_score": "push (log-odds)"}),
                                 hide_index=True)
                else:
                    st.write("No single trait raises the risk by much.")
                if len(down) > 0:
                    st.write("**Lower the risk:**")
                    st.dataframe(down[["meaning", "value", "typical_legit_value", "effect_on_score"]]
                                 .rename(columns={"meaning": "trait", "value": "this URL",
                                                  "typical_legit_value": "typical legitimate URL",
                                                  "effect_on_score": "push (log-odds)"}),
                                 hide_index=True)
                st.caption("How this is computed: starting from a typical legitimate URL, the traits are "
                           "switched to this URL's values in random order (40 times) and we average how "
                           "much each switch moves the feature model's log-odds (sampled Shapley values). "
                           "Positive = towards phishing. The pushes add up to the whole score.")

            if bundle["use"] in ("tfidf", "both"):
                st.subheader("Text pieces that look like phishing")
                clues = explain_text(url, bundle)
                if clues:
                    for piece, value in clues:
                        st.write(f"`{piece}`  (push: {value:.2f})")
                else:
                    st.write("No text piece pushes the score towards phishing.")

            with st.expander("All computed features of this URL"):
                feats = url_features(url)
                st.dataframe(pd.DataFrame({"feature": [FEATURE_TEXT[k] for k in FEATURE_NAMES],
                                           "value": [round(feats[k], 3) for k in FEATURE_NAMES]}),
                             hide_index=True)

# ------------------------------------------------------------------ history tab
with tab_hist:
    st.header("History of checked URLs")
    saved = read_saved_log() if st.session_state.get("save_history", True) else pd.DataFrame(columns=LOG_COLUMNS)
    session_df = pd.DataFrame(st.session_state["history"], columns=LOG_COLUMNS)
    shown = saved if len(saved) > 0 else session_df
    st.caption("Only the URL text, time, score and verdict are stored. Nothing is ever opened.")
    if len(shown) == 0:
        st.info("No URL has been checked yet.")
    else:
        counts = shown["verdict"].value_counts()
        h1, h2, h3, h4 = st.columns(4)
        h1.metric("URLs checked", len(shown))
        h2.metric("Phishing", int(counts.get("Phishing", 0)))
        h3.metric("Suspicious", int(counts.get("Suspicious", 0)))
        h4.metric("Legitimate", int(counts.get("Legitimate", 0)))
        st.dataframe(shown.iloc[::-1], hide_index=True)
        st.download_button("Download history as CSV", shown.to_csv(index=False).encode("utf-8"),
                           file_name="phishguard_history.csv", mime="text/csv")
    st.button("Clear history", on_click=clear_history)

# ------------------------------------------------------------------ tab 2
with tab2:
    st.header("Feature distributions")
    sample_path = BASE / "data" / "sample_urls.csv"
    if sample_path.exists():
        sample = load_csv(sample_path)
        sample["class"] = sample["is_phish"].map({0: "legitimate", 1: "phishing"})
        st.write(f"A random sample of {len(sample):,} URLs from the PhiUSIIL dataset.")

        choice = st.selectbox("Pick a feature", FEATURE_NAMES,
                              format_func=lambda k: FEATURE_TEXT[k])
        upper = sample[choice].quantile(0.99)          # cut the extreme 1% so the plot is readable
        fig, ax = plt.subplots(figsize=(7, 3.5))
        for name, color in [("legitimate", "tab:blue"), ("phishing", "tab:red")]:
            values = sample.loc[sample["class"] == name, choice].clip(upper=upper)
            ax.hist(values, bins=30, alpha=0.55, density=True, label=name, color=color)
        ax.set_xlabel(FEATURE_TEXT[choice] + " (top 1% cut off)")
        ax.set_ylabel("density")
        ax.legend()
        st.pyplot(fig)

        st.write("Average of each feature by class")
        means = sample.groupby("class")[FEATURE_NAMES].mean().T.round(3)
        means.index = [FEATURE_TEXT[k] for k in means.index]
        st.dataframe(means)
    else:
        st.info("data/sample_urls.csv not found.")

    st.header("Model results")
    show_csv_if_exists(BASE / "results" / "url_model_comparison.csv",
                       "URL-text models (5-fold cross-validation)")
    show_csv_if_exists(BASE / "results" / "threshold_table.csv",
                       "Choosing the alert threshold")
    show_csv_if_exists(BASE / "results" / "robustness_table.csv",
                       "Robustness: phishing URLs changed to evade the model")
    show_csv_if_exists(BASE / "results" / "feature_ranking_url_text.csv",
                       "Which URL-text features carry the most information")
    show_csv_if_exists(BASE / "results" / "template_share.csv",
                       "What a 'legitimate' URL looks like in the training data")
    show_csv_if_exists(BASE / "results" / "shortcut_check.csv",
                       "Shortcut check: how much of the score is just the URL's shape?")
    show_csv_if_exists(BASE / "results" / "realworld_sanity.csv",
                       "Sanity check on well-known real websites (small, hand-picked, illustrative)")
    col1, col2 = st.columns(2)
    with col1:
        show_image_if_exists(BASE / "results" / "confusion_roc_final.png",
                             "Final model, out-of-fold predictions")
    with col2:
        show_image_if_exists(ROOT / "results" / "topk_curve.png",
                             "How many features are needed (Mining Lead)")

# ------------------------------------------------------------------ tab 3
with tab3:
    st.header("Cluster explorer")
    st.write("K-means groups of phishing URLs found by the Mining Lead (3 loose groups, "
             "silhouette 0.245, so the groups overlap).")
    cluster_path = ROOT / "results" / "cluster_profiles.csv"
    if cluster_path.exists():
        clusters = load_csv(cluster_path)
        pick = st.selectbox("Cluster", clusters["cluster_name"].tolist())
        row = clusters[clusters["cluster_name"] == pick].iloc[0]
        share = 100 * row["size"] / clusters["size"].sum()
        st.write(f"**{int(row['size']):,} phishing URLs** ({share:.1f}% of phishing URLs)")

        show_cols = ["URLLength", "DomainLength", "NoOfSubDomain", "NoOfDegitsInURL",
                     "SpacialCharRatioInURL", "IsHTTPS"]
        compare = clusters.set_index("cluster_name")[show_cols].T
        st.write("Average values (all clusters side by side)")
        st.dataframe(compare)
        st.write("Most common endings (TLDs): " + str(row["top_TLDs"]))
        st.write("Example URLs (shown as text only):")
        for u in str(row["example_urls"]).split(" | "):
            st.code(u, language=None)
        show_image_if_exists(ROOT / "results" / "clusters_pca.png", "Clusters in a 2D PCA view")
    else:
        st.info("results/cluster_profiles.csv not found. Put the Mining Lead results folder "
                "next to the product folder.")

# ------------------------------------------------------------------ research questions tab
with tab_rq:
    st.header("Research questions")
    st.write("Each question is answered with the method we used and the result tables from the project.")
    for rq in RESEARCH_QUESTIONS:
        with st.expander(rq["question"], expanded=False):
            st.write("**How we studied it:** " + rq["how"])
            st.write("**What the results show:** " + rq["answer"])
            for path, title in rq["tables"]:
                show_csv_if_exists(path, title)
            for path, caption in rq["images"]:
                show_image_if_exists(path, caption)

# ------------------------------------------------------------------ tab 4
with tab4:
    st.header("About PhishGuard")
    st.write(
        "PhishGuard is a DS-311 Data Mining project. It reads only the text of a URL "
        "(length, digits, special characters, sub-domains, character patterns) and gives a risk score."
    )
    st.write(f"Scoring model in use: **{bundle['use']}**")
    st.subheader("Limits you should know")
    st.write(
        "- The training data (PhiUSIIL) has mostly short home-page URLs as legitimate examples, "
        "so long but harmless links (for example a deep link on a big site) can get a higher score.\n"
        "- In this dataset every legitimate URL has the exact shape https://www.name.tld with no path, "
        "no query and no trailing slash, so any other shape (http://, no www., a path) raises the score a lot. "
        "Much of the very high cross-validation score comes from this shape and not from real phishing clues.\n"
        "- Phishers can change their URLs to avoid detection. See the robustness table in the Dashboard tab.\n"
        "- The score is only an estimate. Do not use it as the only protection."
    )
    st.write("Safety rule: URLs are treated as text only and are never opened.")

# ------------------------------------------------------------------ sidebar: memory counter
with st.sidebar:
    st.header("Memory")
    st.checkbox("Save checks to a history file", value=True, key="save_history",
                help="Keeps the count across visits. Stores only URL text, time, score and verdict.")
    n_session = len(st.session_state["history"])
    n_saved = len(read_saved_log()) if st.session_state.get("save_history", True) else None
    st.metric("URLs checked this session", n_session)
    if n_saved is not None:
        st.metric("URLs checked in total (saved)", n_saved)
    st.caption("Open the History tab to see them all.")
