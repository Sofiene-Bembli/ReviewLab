import json
import platform
from importlib.metadata import version

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay, accuracy_score, classification_report, f1_score,
)
from sklearn.pipeline import Pipeline

from src.datasets import ROOT, prepare_data
from src.text_processing import mark_negation


def main():
    training, validation, test, manifest = prepare_data()
    best_model = None
    best_score = -1
    settings = []

    for c in [1, 10]:
        model = Pipeline([
            ("tfidf", TfidfVectorizer(
                preprocessor=mark_negation, lowercase=False, ngram_range=(1, 2),
                min_df=2, max_features=60000, sublinear_tf=True,
            )),
            ("classifier", LogisticRegression(
                C=c, solver="liblinear", max_iter=1000, random_state=42,
            )),
        ])
        model.fit(training["text"], training["label"])
        validation_predictions = model.predict(validation["text"])
        score = f1_score(validation["label"], validation_predictions, average="macro")
        settings.append({"C": c, "validation_macro_f1": float(score)})
        print(f"C={c}: validation macro F1 = {score:.4f}", flush=True)
        if score > best_score:
            best_model = model
            best_score = score

    # Evaluate only after selecting settings on validation data.
    predictions = best_model.predict(test["text"])
    positive_index = list(best_model.classes_).index(1)
    test = test.copy()
    test["prediction"] = predictions
    test["positive_probability"] = best_model.predict_proba(test["text"])[:, positive_index]
    baseline = DummyClassifier(strategy="most_frequent")
    baseline.fit(training["text"], training["label"])
    baseline_predictions = baseline.predict(test["text"])
    metrics = {
        **manifest,
        "selected_C": best_model.named_steps["classifier"].C,
        "validation_macro_f1": float(best_score),
        "test_accuracy": accuracy_score(test["label"], predictions),
        "test_macro_f1": f1_score(test["label"], predictions, average="macro"),
        "correct_test_predictions": int((test["label"] == predictions).sum()),
        "baseline_accuracy": accuracy_score(test["label"], baseline_predictions),
        "vocabulary_size": len(best_model.named_steps["tfidf"].vocabulary_),
        "python_version": platform.python_version(),
        "package_versions": {
            name: version(name) for name in ["scikit-learn", "pandas", "joblib"]
        },
    }
    results = ROOT / "reports"
    models = ROOT / "models"
    results.mkdir(exist_ok=True)
    models.mkdir(exist_ok=True)
    pd.DataFrame(settings).to_csv(results / "validation_comparison.csv", index=False)
    test.to_csv(results / "test_predictions.csv", index=False)
    test[test["label"] != predictions].to_csv(results / "errors.csv", index=False)
    test.groupby("source").apply(
        lambda group: (group["label"] == group["prediction"]).mean(),
        include_groups=False,
    ).rename("accuracy").to_csv(results / "accuracy_by_source.csv")
    (results / "metrics.json").write_text(json.dumps(metrics, indent=2))
    report = classification_report(
        test["label"], predictions, labels=[0, 1],
        target_names=["negative", "positive"], zero_division=0,
    )
    pd.DataFrame(classification_report(
        test["label"], predictions, output_dict=True, zero_division=0,
    )).transpose().to_csv(results / "classification_report.csv")
    ConfusionMatrixDisplay.from_predictions(
        test["label"], predictions, labels=[0, 1],
        display_labels=["negative", "positive"], cmap="Blues",
    )
    plt.title("ReviewLab: UCI test set")
    plt.tight_layout()
    plt.savefig(results / "confusion_matrix.png", dpi=180)
    plt.close()
    temporary = models / "sentiment.tmp"
    joblib.dump(best_model, temporary, compress=3)
    temporary.replace(models / "sentiment.joblib")
    print("\n" + report)
    print(f"Test accuracy: {metrics['test_accuracy']:.2%}")
    print(f"Test macro F1: {metrics['test_macro_f1']:.4f}")
    print("Saved models/sentiment.joblib and reports/metrics.json")


if __name__ == "__main__":
    main()
