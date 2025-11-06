# sentiment_analysis.py
# Customer Sentiment Analysis - end-to-end script
# Requirements: pandas, numpy, textblob, matplotlib, seaborn, nltk
# Run once: python -m textblob.download_corpora

import os
import re
from collections import Counter

import numpy as np
import pandas as pd
from textblob import TextBlob
import matplotlib.pyplot as plt
import seaborn as sns

# -------------------------
# Helpers / configuration
# -------------------------
DEFAULT_RECORDS = 15000
DATA_DIR = "data"
OUT_DIR = "outputs"
RAW_FILENAME = os.path.join(DATA_DIR, "reviews.csv")
PROCESSED_FILENAME = os.path.join(DATA_DIR, "reviews_processed.csv")
SUMMARY_FILENAME = os.path.join(OUT_DIR, "sentiment_summary.csv")
POS_WORDS_FILE = os.path.join(OUT_DIR, "pos_top_words.csv")
NEG_WORDS_FILE = os.path.join(OUT_DIR, "neg_top_words.csv")
DIST_PLOT = os.path.join(OUT_DIR, "sentiment_distribution.png")


def ensure_dirs():
    os.makedirs(DATA_DIR, exist_ok=True)
    os.makedirs(OUT_DIR, exist_ok=True)


# -------------------------
# Data generation / loading
# -------------------------
def generate_synthetic_reviews(n=DEFAULT_RECORDS, seed=42):
    np.random.seed(seed)
    products = ["Product A", "Product B", "Product C", "Product D"]
    sample_texts = [
        "Excellent product, loved it",
        "Terrible quality, broke in a day",
        "Good value for money",
        "Not worth the price",
        "Amazing! Highly recommend",
        "Shipping was late and the product was damaged",
        "Customer service was helpful",
        "Average experience",
        "Works as described",
        "Exceeded expectations",
    ]
    ratings = np.random.choice([1, 2, 3, 4, 5], size=n, p=[0.1, 0.1, 0.2, 0.35, 0.25])
    texts = [np.random.choice(sample_texts) for _ in range(n)]
    df = pd.DataFrame(
        {
            "review_id": range(1, n + 1),
            "product": np.random.choice(products, size=n),
            "rating": ratings,
            "review_text": texts,
        }
    )
    return df


# -------------------------
# Text processing & sentiment
# -------------------------
def clean_text(s):
    s = str(s).lower()
    s = re.sub(r"http\S+", "", s)  # remove URLs
    s = re.sub(r"[^a-z0-9\s]", "", s)  # remove punctuation
    s = re.sub(r"\s+", " ", s).strip()
    return s


def get_polarity(text):
    try:
        return TextBlob(text).sentiment.polarity
    except Exception:
        return 0.0


def get_subjectivity(text):
    try:
        return TextBlob(text).sentiment.subjectivity
    except Exception:
        return 0.0


def label_sentiment(p, pos_thresh=0.1, neg_thresh=-0.1):
    if p > pos_thresh:
        return "positive"
    if p < neg_thresh:
        return "negative"
    return "neutral"


def top_words(df_subset, n=15):
    words = " ".join(df_subset["clean_text"].astype(str)).split()
    cnt = Counter(words)
    stop = set(
        [
            "the",
            "and",
            "was",
            "is",
            "a",
            "an",
            "it",
            "for",
            "to",
            "in",
            "of",
            "on",
            "with",
            "this",
            "that",
            "i",
            "we",
            "they",
            "you",
        ]
    )
    filtered = [(w, c) for w, c in cnt.items() if w not in stop and len(w) > 2]
    filtered.sort(key=lambda x: x[1], reverse=True)
    return filtered[:n]


# -------------------------
# Main pipeline
# -------------------------
def main(use_synthetic=True):
    ensure_dirs()

    if use_synthetic:
        if not os.path.exists(RAW_FILENAME):
            print(f"Generating synthetic reviews -> {RAW_FILENAME}")
            df = generate_synthetic_reviews(DEFAULT_RECORDS)
            df.to_csv(RAW_FILENAME, index=False)
        else:
            df = pd.read_csv(RAW_FILENAME)
    else:
        if not os.path.exists(RAW_FILENAME):
            raise FileNotFoundError(f"Raw data not found at {RAW_FILENAME}. Set use_synthetic=True or place your CSV.")
        df = pd.read_csv(RAW_FILENAME)

    # Basic columns check
    if "review_text" not in df.columns:
        raise ValueError("Input CSV must contain a 'review_text' column (and optionally 'product', 'rating').")

    # Clean text
    df["clean_text"] = df["review_text"].apply(clean_text)

    # Sentiment scoring
    df["polarity"] = df["clean_text"].apply(get_polarity)
    df["subjectivity"] = df["clean_text"].apply(get_subjectivity)
    df["sentiment"] = df["polarity"].apply(label_sentiment)

    # Aggregation for BI (product x sentiment)
    summary = df.groupby(["product", "sentiment"]).size().unstack(fill_value=0).reset_index()
    # Ensure columns exist
    for col in ["negative", "neutral", "positive"]:
        if col not in summary.columns:
            summary[col] = 0
    summary["total_reviews"] = summary[["negative", "neutral", "positive"]].sum(axis=1)
    summary["positive_ratio"] = (summary["positive"] / summary["total_reviews"]).fillna(0)
    summary.to_csv(SUMMARY_FILENAME, index=False)

    # Save processed
    df.to_csv(PROCESSED_FILENAME, index=False)

    # Top words
    pos_top = top_words(df[df["sentiment"] == "positive"])
    neg_top = top_words(df[df["sentiment"] == "negative"])
    pd.DataFrame(pos_top, columns=["word", "count"]).to_csv(POS_WORDS_FILE, index=False)
    pd.DataFrame(neg_top, columns=["word", "count"]).to_csv(NEG_WORDS_FILE, index=False)

    # Plot distribution
    plt.figure(figsize=(6, 3.6))
    sns.countplot(x="sentiment", data=df, order=["negative", "neutral", "positive"])
    plt.title("Overall Sentiment Distribution")
    plt.tight_layout()
    plt.savefig(DIST_PLOT, dpi=150)
    plt.close()

    print("DONE. Produced:")
    print(f" - {PROCESSED_FILENAME}")
    print(f" - {SUMMARY_FILENAME}")
    print(f" - {DIST_PLOT}")
    print(f" - {POS_WORDS_FILE}")
    print(f" - {NEG_WORDS_FILE}")


if __name__ == "__main__":
    # Set use_synthetic=False if you put a real CSV at data/reviews.csv
    main(use_synthetic=True)
