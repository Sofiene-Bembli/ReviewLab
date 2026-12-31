import csv
import io
import re
from collections import Counter

import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

from src.text_processing import normalize_text


STOP_WORDS = set(ENGLISH_STOP_WORDS) | {"product", "products", "item", "items", "really", "just"}


def review_counts(frame):
    positive = int(frame["sentiment"].eq("Positive").sum())
    negative = int(frame["sentiment"].eq("Negative").sum())
    total = positive + negative
    return {
        "total": total,
        "positive": positive,
        "negative": negative,
        "positive_rate": positive / total if total else 0,
    }


def product_summary(frame):
    if frame.empty:
        return pd.DataFrame(columns=["Product", "Reviews", "Positive", "Negative", "Positive rate"])
    counts = pd.crosstab(frame["product"], frame["sentiment"]).reindex(
        columns=["Positive", "Negative"], fill_value=0
    )
    counts["Reviews"] = counts["Positive"] + counts["Negative"]
    counts["Positive rate"] = counts["Positive"] / counts["Reviews"] * 100
    counts = counts.reset_index().rename(columns={"product": "Product"})
    return counts[["Product", "Reviews", "Positive", "Negative", "Positive rate"]].sort_values(
        ["Reviews", "Product"], ascending=[False, True]
    ).reset_index(drop=True)


def common_words(frame, sentiment, limit=10):
    counter = Counter()
    for review in frame.loc[frame["sentiment"] == sentiment, "review"]:
        words = set()
        tokens = re.findall(r"\b[a-z]{2,}\b", normalize_text(review))
        for index, word in enumerate(tokens):
            if word in STOP_WORDS:
                continue
            if index > 0 and tokens[index - 1] in {"not", "never", "no"}:
                word = f"{tokens[index - 1]} {word}"
            words.add(word)
        counter.update(words)
    rows = sorted(counter.items(), key=lambda item: (-item[1], item[0]))[:limit]
    return pd.DataFrame(rows, columns=["Word", "Reviews"])


def prepare_import(payload, model):
    from src.sentiment import predict_reviews

    try:
        header = next(csv.reader(io.StringIO(payload.decode("utf-8-sig"))), [])
        frame = pd.read_csv(io.BytesIO(payload), dtype=str, keep_default_na=False, encoding="utf-8-sig")
    except (ValueError, UnicodeError, csv.Error, pd.errors.ParserError) as error:
        raise ValueError("Upload a UTF-8 CSV file with product and review columns.") from error
    header = [name.strip().lower() for name in header]
    if len(header) != len(set(header)):
        raise ValueError("Column names must be unique.")
    frame.columns = frame.columns.str.strip().str.lower()
    if frame.columns.duplicated().any():
        raise ValueError("Column names must be unique.")
    if not {"product", "review"}.issubset(frame.columns):
        raise ValueError("The CSV needs two columns named product and review.")
    if frame.empty:
        raise ValueError("The CSV contains no reviews.")
    if len(frame) > 5000:
        raise ValueError("Import up to 5,000 reviews at a time.")
    frame["product"] = frame["product"].str.strip().replace("", "General")
    frame["review"] = frame["review"].str.strip()
    valid = frame["review"].str.len().between(1, 2000) & frame["product"].str.len().between(1, 100)
    selected = frame.loc[valid, ["product", "review"]].copy()
    records = []
    for row, prediction in zip(selected.to_dict("records"), predict_reviews(model, selected["review"].tolist())):
        if prediction is not None:
            records.append({**row, **prediction})
    return records, len(frame) - len(records)


def export_reviews(frame):
    exported = frame[["id", "product", "review", "sentiment", "confidence", "source", "created_at"]].copy()
    exported["confidence"] = (exported["confidence"] * 100).round(1)
    for column in ["product", "review"]:
        exported[column] = exported[column].map(
            lambda value: "'" + value if value.lstrip().startswith(("=", "+", "-", "@")) else value
        )
    return exported.to_csv(index=False).encode("utf-8-sig")
