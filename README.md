# 🎭 IMDB Review Sentiment Classifier

Classifies 50,000 IMDB movie reviews as **positive / negative** with TF-IDF + Multinomial Naive Bayes, handles **negation correctly**, and profiles the corpus statistically.

> **Course:** Artificial Intelligence – Major (Minor) Project  
> **Stack:** Python 3.9+, pandas, NumPy, NLTK, scikit-learn

## Business scenario
A streaming service added 300 films, each with thousands of imported IMDB reviews. The content team needs an automatic positive/negative label per review to compute a **per-film positivity score** (share of reviews predicted positive) instead of reading them by hand.

## Dataset
| | |
|---|---|
| Name | IMDB Dataset of 50K Movie Reviews |
| Kaggle | <https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews> |
| Original | Maas et al., *Learning Word Vectors for Sentiment Analysis*, ACL 2011 – <https://ai.stanford.edu/~amaas/data/sentiment/> |
| File | `IMDB Dataset.csv` – columns `review`, `sentiment` |
| Rows | 50,000 (25,000 positive / 25,000 negative → baseline 0.500) |
| License | Free for research/education **with citation** |

## Project structure
```
imdb-sentiment-classifier/
├── imdb_sentiment_classifier.py   # DELIVERABLE: the one Python file (docstrings + "why" comments)
├── LIMITATIONS.md                 # DELIVERABLE: two-limitation paragraph
├── outputs/
│   ├── console_output_SAMPLE_DEMO.txt   # prototype log (synthetic data, 2,000-row sample)
│   └── console_output_FULL_DEMO.txt     # prototype log (synthetic data, full run)
├── prototype/
│   ├── prototype_demo.py          # runs the REAL script on synthetic data, no NLTK needed
│   └── IMDB_Dataset_SYNTHETIC.csv
├── requirements.txt  .gitignore  LICENSE  README.md
```

## Quick start
```bash
git clone https://github.com/<your-username>/imdb-sentiment-classifier.git
cd imdb-sentiment-classifier
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
# download "IMDB Dataset.csv" from Kaggle into this folder, then:
python imdb_sentiment_classifier.py                   # 20,000-row stratified sample (fast)
python imdb_sentiment_classifier.py --full            # all 50,000 rows (several minutes)
```
The console output is mirrored to `console_output.txt` (change with `--out`). NLTK data (punkt, stopwords, wordnet) downloads automatically on first run.

**Try it without the dataset or NLTK:** `python prototype/prototype_demo.py [--full]`

## Pipeline
| Part | Step | Detail |
|---|---|---|
| 1 | Load & explore | rows, label %, baseline, `word_count` mean/median/mode band/variance/std, skew verdict, groupby sentiment, `duplicated().sum()` |
| 2 | `clean_review()` | strip HTML → lowercase → expand `n't` → `word_tokenize` → drop stop words **except** negations → alphabetic only → `WordNetLemmatizer` |
| 2 | Optimisation | lemmatizer & stop-word set built once at module level; timed against rebuilding per call on 1,000 reviews |
| 2 | Demo | one review printed raw → HTML-stripped → tokenized → stop words removed → stemmed → lemmatized |
| 3 | Split | stratified 80/20 **before** vectorizing (no leakage); 20k sample first, then `--full` |
| 3 | Model | `TfidfVectorizer(ngram_range=(1,2), min_df=5, max_df=0.8, max_features=50000, sublinear_tf=True)` + `MultinomialNB(alpha=0.5)` |
| 3 | Report | accuracy vs 0.500 baseline, classification report, confusion matrix |
| 3 | Interpretation | 20 most positive / negative terms from `feature_log_prob_` (log-ratio), bigram count check (≥3) |

## Key design decisions (the "why")
- **Negation survives.** `not, no, never, nor, neither, cannot` are removed from the stop list. Contractions are expanded first (`don't → do not`) because `word_tokenize` yields `n't`, which `isalpha()` would otherwise delete.
- **Median over mean** for review length: word counts are right-skewed by a few very long reviews.
- **Split before TF-IDF** so test documents never influence vocabulary or IDF weights.
- **Log-ratio for top terms** (`log P(w|pos) − log P(w|neg)`) instead of raw class probability, otherwise "movie" and "film" top both lists.
- **Duplicates reported, kept** (`DROP_DUPLICATES = False`). The real file contains a few hundred; set `True` for a stricter evaluation.

## Results
> ⚠️ The logs in `outputs/` use **synthetic** reviews and a simplified NLTK stand-in, so they only demonstrate the output format and that the pipeline runs (prototype accuracy 0.96–0.97 is meaningless for real IMDB).  
> After running on the real data, paste your numbers here. As a sanity range, TF-IDF + Naive Bayes on this dataset commonly lands in the high-80s % accuracy; if you see ~50% or ~99% something is wrong (label mix-up or leakage).

| Run | Accuracy | Baseline | Notes |
|---|---|---|---|
| Sample (20,000) | _fill in_ | 0.500 | |
| Full (50,000) | _fill in_ | 0.500 | |

## Limitations
See [LIMITATIONS.md](LIMITATIONS.md).

## Citation
Maas, A. L., Daly, R. E., Pham, P. T., Huang, D., Ng, A. Y., & Potts, C. (2011). *Learning Word Vectors for Sentiment Analysis.* ACL 2011.

## License
MIT (code). Dataset licensed for research/education with citation.
