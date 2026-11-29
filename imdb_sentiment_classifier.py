"""
IMDB Review Sentiment Classifier
================================

Business scenario
-----------------
A streaming service imported ~thousands of IMDB reviews for each of 300 new
films. The content team needs an automatic positive / negative label on every
review so a per-film "positivity score" can be computed without reading them.

What this script does
---------------------
Part 1  Load + explore the 50,000-review corpus (descriptive statistics).
Part 2  Clean the text with an NLP pipeline that KEEPS negations
        ("not good" must not become "good").
Part 3  TF-IDF (1-2 grams) + Multinomial Naive Bayes, evaluated against the
        50 % majority-class baseline, plus the most informative terms.

Usage
-----
    python imdb_sentiment_classifier.py                 # 20,000-row sample (fast)
    python imdb_sentiment_classifier.py --full          # all 50,000 rows
    python imdb_sentiment_classifier.py --data "path/IMDB Dataset.csv" --out run1.txt

Console output is mirrored to a text file (default: console_output.txt).

Dataset: Maas et al., "Learning Word Vectors for Sentiment Analysis", ACL 2011.
         Kaggle copy: lakshmi25npathi/imdb-dataset-of-50k-movie-reviews
"""

import argparse
import re
import sys
import time

import numpy as np
import pandas as pd

import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer, WordNetLemmatizer
from nltk.tokenize import word_tokenize

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB

# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------
RANDOM_STATE = 42          # one seed everywhere -> reproducible numbers
DEFAULT_SAMPLE_SIZE = 20_000
TEST_FRACTION = 0.20
DROP_DUPLICATES = False    # report duplicates (Part 1) but keep them, see LIMITATIONS

# --------------------------------------------------------------------------
# NLTK resources - downloaded once (quiet = no output if already present)
# --------------------------------------------------------------------------
for _pkg in ("punkt", "punkt_tab", "stopwords", "wordnet", "omw-1.4"):
    nltk.download(_pkg, quiet=True)

# --------------------------------------------------------------------------
# Module-level NLP objects (built ONCE, not inside clean_review)
# --------------------------------------------------------------------------
# WHY: stopwords.words() re-reads a file from disk on every call and
# WordNetLemmatizer() adds object-creation overhead. Doing that for each of
# 50,000 reviews wastes time; module level pays the cost one time only.
NEGATIONS = {"not", "no", "never", "nor", "neither", "cannot"}
# Negations are removed from the stop list: "not good" and "good" are opposite
# sentiments, so dropping "not" would silently flip the meaning.
STOP_WORDS = set(stopwords.words("english")) - NEGATIONS
LEMMATIZER = WordNetLemmatizer()
STEMMER = PorterStemmer()      # only used for the stage-by-stage demo in Part 2

HTML_TAG_RE = re.compile(r"<[^>]+>")          # <br />, <i>, </b> ...


# ==========================================================================
# Helper: mirror everything printed to a text file
# ==========================================================================
class Tee:
    """File-like object that writes to several streams (console + log file)."""

    def __init__(self, *streams):
        self.streams = streams

    def write(self, data):
        for s in self.streams:
            s.write(data)

    def flush(self):
        for s in self.streams:
            s.flush()


def banner(title: str) -> None:
    print("\n" + "=" * 78)
    print(title)
    print("=" * 78)


# ==========================================================================
# PART 2 building blocks - text cleaning
# ==========================================================================
def strip_html(text: str) -> str:
    """Replace HTML tags with a space (so 'end.<br />Next' -> 'end. Next')."""
    return HTML_TAG_RE.sub(" ", text)


def expand_contractions(text: str) -> str:
    """Turn n't contractions into an explicit ' not' BEFORE tokenizing.

    WHY: word_tokenize splits "don't" into ["do", "n't"]. "n't" contains an
    apostrophe, so the later isalpha() filter would delete it and the negation
    would be lost ("don't like" -> "like"). "can't" would also leave a stray
    token "ca". Rewriting the text first keeps the negation as the word 'not'.
    """
    text = text.replace("\u2019", "'")                 # curly -> straight apostrophe
    text = re.sub(r"\bcan't\b", "can not", text)
    text = re.sub(r"\bwon't\b", "will not", text)
    text = re.sub(r"\bain't\b", "is not", text)
    return re.sub(r"n't\b", " not", text)


def clean_review(text: str) -> str:
    """Full cleaning pipeline: raw review -> space-joined lemmas.

    Steps: strip HTML -> lowercase -> (expand n't) -> word_tokenize ->
           remove stop words (keeping negations) -> keep alphabetic tokens ->
           lemmatize.
    """
    text = strip_html(text).lower()
    text = expand_contractions(text)
    tokens = word_tokenize(text)
    tokens = [t for t in tokens if t not in STOP_WORDS]   # negations survive
    tokens = [t for t in tokens if t.isalpha()]           # drop digits/punct
    return " ".join(LEMMATIZER.lemmatize(t) for t in tokens)


def clean_review_slow(text: str) -> str:
    """Identical output to clean_review, but rebuilds objects on EVERY call.

    Exists only to measure how much the module-level optimisation saves.
    """
    stop_words = set(stopwords.words("english")) - NEGATIONS   # re-read each call
    lemmatizer = WordNetLemmatizer()                            # re-created each call
    text = expand_contractions(strip_html(text).lower())
    tokens = [t for t in word_tokenize(text) if t not in stop_words]
    tokens = [t for t in tokens if t.isalpha()]
    return " ".join(lemmatizer.lemmatize(t) for t in tokens)


# ==========================================================================
# PART 1 - Load and explore
# ==========================================================================
def part1_explore(data: pd.DataFrame) -> pd.DataFrame:
    banner("PART 1 - LOAD AND EXPLORE (STATISTICS)")

    # ---- 1. rows, label counts, percentages, baseline ---------------------
    counts = data["sentiment"].value_counts()
    pct = data["sentiment"].value_counts(normalize=True) * 100
    baseline = counts.max() / len(data)
    print(f"Row count                : {len(data):,}")
    print("Label counts / percentages:")
    for label in counts.index:
        print(f"   {label:<9}: {counts[label]:>7,}  ({pct[label]:.2f}%)")
    print(f"Majority-class baseline  : {baseline:.3f}  "
          "(accuracy of always guessing the biggest class)")

    # ---- 2. word_count + descriptive stats --------------------------------
    # split() on whitespace is a fast, good-enough word count; it also counts
    # HTML tokens like '<br' as words, which is acceptable for a rough profile.
    data = data.copy()
    data["word_count"] = data["review"].str.split().str.len()
    wc = data["word_count"]
    exact_mode = int(wc.mode().iloc[0])
    band_width = 50
    bands = (wc // band_width) * band_width            # 0, 50, 100, ...
    top_band = int(bands.mode().iloc[0])
    print("\nword_count statistics:")
    print(f"   Mean                  : {wc.mean():.2f}")
    print(f"   Median                : {wc.median():.1f}")
    print(f"   Mode (exact value)    : {exact_mode}")
    print(f"   Mode band ({band_width}-word)   : {top_band}-{top_band + band_width - 1} "
          f"words  ({(bands == top_band).sum():,} reviews)")
    print(f"   Variance              : {wc.var():,.2f}")
    print(f"   Standard deviation    : {wc.std():.2f}")
    print(f"   Min / Max             : {wc.min()} / {wc.max()}")

    # ---- 3. skew: mean vs median ------------------------------------------
    gap = wc.mean() - wc.median()
    skew = wc.skew()
    direction = "right (positive)" if gap > 0 else "left (negative)"
    print("\nMean vs median:")
    print(f"   mean - median = {gap:+.2f} words ; pandas skewness = {skew:.2f}")
    if abs(skew) > 0.5:
        print(f"   -> The column is skewed to the {direction}: a minority of very long "
              "reviews drags the mean away from the typical review.")
        print("   -> Quote the MEDIAN as the 'typical' length; the mean is "
              "not robust to those outliers.")
    else:
        print("   -> Mean and median are close: roughly symmetric, either is fine.")

    # ---- 4. groupby sentiment ---------------------------------------------
    by_label = data.groupby("sentiment")["word_count"].agg(["mean", "median"]).round(2)
    print("\nMean / median word_count by sentiment:")
    print(by_label.to_string())
    diff = by_label["mean"].max() - by_label["mean"].min()
    rel = diff / by_label["mean"].min() * 100
    verdict = "small (<5%) - length alone is NOT a useful signal" if rel < 5 \
        else "meaningful - length carries some signal"
    print(f"   Difference of means: {diff:.2f} words ({rel:.1f}%) -> {verdict}")

    # ---- 5. duplicates -----------------------------------------------------
    dups = int(data.duplicated().sum())
    print(f"\nDuplicate rows (data.duplicated().sum()): {dups:,}")
    return data


# ==========================================================================
# PART 2 - Clean (NLP)
# ==========================================================================
def part2_clean(data: pd.DataFrame) -> pd.DataFrame:
    banner("PART 2 - CLEAN (NLP)")

    # ---- 8. timing: module-level vs rebuilt-per-call -----------------------
    probe = data["review"].head(1000)
    clean_review("warm up")                    # first call loads WordNet lazily
    clean_review_slow("warm up")               # so neither run pays that one-off cost

    t0 = time.perf_counter()
    for r in probe:
        clean_review_slow(r)
    slow = time.perf_counter() - t0

    t0 = time.perf_counter()
    for r in probe:
        clean_review(r)
    fast = time.perf_counter() - t0
    print(f"Timing on {len(probe):,} reviews:")
    print(f"   objects rebuilt inside function : {slow:7.2f} s")
    print(f"   objects built once (module)     : {fast:7.2f} s")
    print(f"   speed-up                        : {slow / fast:5.1f}x  "
          f"({slow - fast:.2f} s saved per 1,000 reviews)")

    # ---- 9. one review, every stage ----------------------------------------
    sample = next((r for r in data["review"] if "<br />" in r and len(r) < 400),
                  data["review"].iloc[0])
    s1 = sample
    s2 = strip_html(s1)
    s3 = word_tokenize(expand_contractions(s2.lower()))
    s4 = [t for t in s3 if t not in STOP_WORDS]
    s4a = [t for t in s4 if t.isalpha()]
    s5 = [STEMMER.stem(t) for t in s4a]
    s6 = [LEMMATIZER.lemmatize(t) for t in s4a]
    print("\nOne review at every stage:")
    print(f"   1. RAW             : {s1}")
    print(f"   2. HTML STRIPPED   : {s2}")
    print(f"   3. TOKENIZED       : {s3}")
    print(f"   4. STOP WORDS OUT  : {s4a}")
    print(f"   5. STEMMED         : {s5}")
    print(f"   6. LEMMATIZED      : {s6}")
    print("\nWhy lemmatization (not stemming) is used in the final pipeline:")
    print("   Lemmatization maps words to real dictionary forms (movies -> movie), "
          "so the TF-IDF vocabulary stays readable and the top positive/negative "
          "terms can be interpreted by the content team.")
    print("   Stemming chops suffixes by rule and produces non-words "
          "(e.g. 'terribl', 'movi') that blur distinct words together and make "
          "the model's most informative features hard to explain.")

    # ---- 10. apply to whole column -----------------------------------------
    print(f"\nCleaning all {len(data):,} reviews ...")
    t0 = time.perf_counter()
    data = data.copy()
    data["clean"] = data["review"].map(clean_review)
    print(f"Done in {time.perf_counter() - t0:.1f} s")
    empty = int((data["clean"] == "").sum())
    print(f"Reviews that cleaned to an EMPTY string: {empty:,}")
    return data


# ==========================================================================
# PART 3 - Classify
# ==========================================================================
def top_terms(vectorizer, model, n: int = 20):
    """Return (most_positive, most_negative) terms ranked by log-odds.

    feature_log_prob_[c, j] = log P(word j | class c). Subtracting the negative
    row from the positive row gives a log-likelihood ratio: big positive value
    = word is far more likely in positive reviews. Ranking by ratio (instead of
    raw class probability) avoids both lists being filled with 'movie'/'film'.
    """
    terms = np.array(vectorizer.get_feature_names_out())
    classes = list(model.classes_)                       # ['negative', 'positive']
    ratio = (model.feature_log_prob_[classes.index("positive")]
             - model.feature_log_prob_[classes.index("negative")])
    order = np.argsort(ratio)
    return list(zip(terms[order[::-1][:n]], ratio[order[::-1][:n]])), \
        list(zip(terms[order[:n]], ratio[order[:n]]))


def part3_classify(data: pd.DataFrame, run_label: str):
    banner(f"PART 3 - CLASSIFY  ({run_label}: {len(data):,} reviews)")

    # ---- 11. split BEFORE vectorizing, stratified --------------------------
    # WHY before: fitting TF-IDF on all data lets test-set vocabulary and
    # document frequencies leak into training (data leakage).
    X_train, X_test, y_train, y_test = train_test_split(
        data["clean"], data["sentiment"], test_size=TEST_FRACTION,
        stratify=data["sentiment"], random_state=RANDOM_STATE)
    print(f"Train: {len(X_train):,} rows | Test: {len(X_test):,} rows "
          f"(stratified, seed {RANDOM_STATE})")

    # ---- 12. vectorize + train ---------------------------------------------
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=5, max_df=0.8,
                          max_features=50000, sublinear_tf=True)
    Xtr = vec.fit_transform(X_train)          # learn vocabulary on TRAIN only
    Xte = vec.transform(X_test)               # reuse it on TEST
    print(f"TF-IDF matrix: {Xtr.shape[0]:,} docs x {Xtr.shape[1]:,} features")
    model = MultinomialNB(alpha=0.5)
    model.fit(Xtr, y_train)

    # ---- 13. evaluation -----------------------------------------------------
    pred = model.predict(Xte)
    acc = accuracy_score(y_test, pred)
    baseline = y_test.value_counts(normalize=True).max()
    print(f"\nAccuracy        : {acc:.4f}")
    print(f"Baseline        : {baseline:.3f}")
    print(f"Improvement     : {acc - baseline:+.4f} ({(acc - baseline) * 100:+.1f} points)")
    print("\nClassification report:")
    print(classification_report(y_test, pred, digits=4))
    labels = list(model.classes_)
    cm = pd.DataFrame(confusion_matrix(y_test, pred, labels=labels),
                      index=[f"actual {l}" for l in labels],
                      columns=[f"pred {l}" for l in labels])
    print("Confusion matrix:")
    print(cm.to_string())

    # ---- 14. most informative terms -----------------------------------------
    pos, neg = top_terms(vec, model, 20)
    for title, items in (("20 MOST POSITIVE terms", pos), ("20 MOST NEGATIVE terms", neg)):
        n_bi = sum(" " in t for t, _ in items)
        print(f"\n{title}  (bigrams: {n_bi}/20)")
        for i, (term, score) in enumerate(items, 1):
            tag = "bigram" if " " in term else ""
            print(f"   {i:>2}. {term:<24} log-ratio {score:+.3f}  {tag}")
        if n_bi < 3:
            print("   !! fewer than 3 bigrams - consider lowering min_df or checking ngram_range")
    return vec, model


def negation_demo(vec, model) -> None:
    """Show that 'not good' / 'not bad' are handled in the right direction."""
    banner("NEGATION CHECK + PER-FILM POSITIVITY SCORE (business scenario)")
    probes = [
        "This film was good, I loved it.",
        "This film was not good at all.",
        "The movie was not bad, quite enjoyable.",
        "I never wanted to watch this again, it was a boring mess.",
        "I couldn't stop laughing, brilliant and moving.",
    ]
    cleaned = [clean_review(p) for p in probes]
    proba = model.predict_proba(vec.transform(cleaned))[:, list(model.classes_).index("positive")]
    for text, c, p in zip(probes, cleaned, proba):
        print(f"   P(positive)={p:.2f}  ->  {'positive' if p >= .5 else 'negative'}")
        print(f"      raw  : {text}\n      clean: {c}")
    print(f"\nPer-film positivity score = share of reviews predicted positive.")
    print(f"   e.g. these {len(probes)} imaginary reviews of one film -> "
          f"{(proba >= 0.5).mean():.0%} positive")


# ==========================================================================
# main
# ==========================================================================
def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="IMDB Dataset.csv", help="path to the Kaggle CSV")
    ap.add_argument("--out", default="console_output.txt", help="text file for the log")
    ap.add_argument("--full", action="store_true", help="use all rows (default: sample)")
    ap.add_argument("--sample-size", type=int, default=DEFAULT_SAMPLE_SIZE)
    args = ap.parse_args(argv)

    log = open(args.out, "w", encoding="utf-8")
    original_stdout = sys.stdout
    sys.stdout = Tee(original_stdout, log)
    try:
        started = time.perf_counter()
        data = pd.read_csv(args.data)
        print(f"IMDB Review Sentiment Classifier | file: {args.data} | "
              f"mode: {'FULL' if args.full else 'SAMPLE'}")

        data = part1_explore(data)                       # Part 1 always on every row
        if DROP_DUPLICATES:
            data = data.drop_duplicates().reset_index(drop=True)

        if args.full or len(data) <= args.sample_size:
            run_label = "full run"
        else:
            # stratified sample keeps the 50/50 balance while iterating quickly
            data, _ = train_test_split(data, train_size=args.sample_size,
                                       stratify=data["sentiment"],
                                       random_state=RANDOM_STATE)
            data = data.reset_index(drop=True)
            run_label = "sample run"

        data = part2_clean(data)
        vec, model = part3_classify(data, run_label)
        negation_demo(vec, model)
        print(f"\nTotal run time: {time.perf_counter() - started:.1f} s")
        print(f"Log saved to : {args.out}")
    finally:
        sys.stdout = original_stdout
        log.close()


if __name__ == "__main__":
    main()
