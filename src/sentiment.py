from pathlib import Path

import joblib
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "sentiment.joblib"
MAX_REVIEW_LENGTH = 2000


def load_model():
    return joblib.load(MODEL_PATH)


def predict_reviews(model, texts):
    if not texts:
        return []
    vectorizer = model.named_steps["tfidf"]
    vectors = vectorizer.transform(texts)
    known = vectors.getnnz(axis=1) > 0
    results = [None] * len(texts)
    indices = [i for i, value in enumerate(known) if value]
    if not indices:
        return results
    selected = vectors[indices]
    classifier = model.named_steps["classifier"]
    labels = classifier.predict(selected)
    positive_index = list(classifier.classes_).index(1)
    probabilities = classifier.predict_proba(selected)[:, positive_index]
    for index, label, probability in zip(indices, labels, probabilities):
        positive = float(probability)
        results[index] = {
            "sentiment": "Positive" if label == 1 else "Negative",
            "positive_probability": positive,
            "confidence": positive if label == 1 else 1 - positive,
        }
    return results


def predict_review(model, text):
    text = text.strip()
    if not text:
        raise ValueError("Write a review before analyzing it.")
    if len(text) > MAX_REVIEW_LENGTH:
        raise ValueError("Keep the review below 2,000 characters.")
    result = predict_reviews(model, [text])[0]
    if result is None:
        raise ValueError("The model does not recognize this wording. Try a short English review.")
    return result


def word_contributions(model, text, limit=8):
    vectorizer = model.named_steps["tfidf"]
    vector = vectorizer.transform([text])
    names = vectorizer.get_feature_names_out()
    weights = model.named_steps["classifier"].coef_[0]
    rows = []
    for index, value in zip(vector.indices, vector.data):
        contribution = float(value * weights[index])
        if contribution:
            rows.append({
                "Word or phrase": names[index].replace("_neg", " (negated)"),
                "Contribution": contribution,
                "Supports": "Positive" if contribution > 0 else "Negative",
            })
    rows.sort(key=lambda row: abs(row["Contribution"]), reverse=True)
    return pd.DataFrame(rows[:limit])
