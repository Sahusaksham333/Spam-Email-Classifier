"""
Spam classifier training pipeline.

IMPORTANT DATA NOTE:
The source CSV (emails.csv) is a PRE-VECTORIZED word-count matrix --
each of the 3000 feature columns is a vocabulary word, and each cell
is how many times that word appeared in a given email. This is NOT
raw email text. Consequently this pipeline does not perform NLTK
tokenization, lemmatization, or stopword removal -- there is no text
left to process. It also does not refit a fresh TF-IDF vectorizer
from scratch, since the counts are already aggregated; rather, it
applies TfidfTransformer directly to the existing count matrix
(this re-weights the counts via document-frequency, which is the
mathematically correct way to derive TF-IDF when starting from counts
rather than raw documents).

If you need the full from-scratch NLP pipeline (cleaning, tokenizing,
lemmatizing raw text), you need the original raw-text dataset, not
this matrix.

Outputs (saved to ../models/artifacts/):
    vectorizer.joblib   - fitted TfidfTransformer
    model_nb.joblib      model_lr.joblib      model_rf.joblib
    model_knn.joblib     model_svm.joblib
    feature_columns.joblib  (the 3000 vocabulary words, in order)
    metrics.json         - accuracy / precision / recall / f1 per model
    confusion_matrices.json
"""

import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC

HERE = Path(__file__).resolve().parent
DATA_PATH = HERE.parent / "data" / "emails.csv"
ARTIFACT_DIR = HERE / "artifacts"
RANDOM_STATE = 10  # matches the thesis's train_test_split(random_state=10)


def load_data():
    df = pd.read_csv(DATA_PATH)
    # First column is an email identifier string ("Email 1", ...), last is the label.
    feature_cols = df.columns[1:-1].tolist()
    X = df[feature_cols].values.astype(np.float64)
    y = df["Prediction"].values
    return X, y, feature_cols


def build_models():
    """
    Mirrors the five-model bank from the thesis. n_neighbors=9 and
    n_estimators=19 were the values the thesis reported as best after
    iterative tuning on Bag-of-Words/TF-IDF; reused here as sensible
    defaults rather than re-running that search, since re-tuning from
    scratch is out of scope unless you want a grid search added.
    """
    return {
        "nb": MultinomialNB(),
        "lr": LogisticRegression(max_iter=1000),
        "rf": RandomForestClassifier(n_estimators=19, random_state=RANDOM_STATE),
        "knn": KNeighborsClassifier(n_neighbors=9),
        "svm": SVC(probability=True, random_state=RANDOM_STATE),
    }


def majority_vote(predictions_by_model: dict, spam_label=1):
    """Stacks predictions from each model and returns the majority class per row."""
    stacked = np.column_stack(list(predictions_by_model.values()))
    spam_counts = (stacked == spam_label).sum(axis=1)
    threshold = len(predictions_by_model) / 2
    return (spam_counts > threshold).astype(int)


def main():
    print("Loading data...")
    X, y, feature_cols = load_data()
    print(f"  {X.shape[0]} emails, {X.shape[1]} features, "
          f"{y.mean():.1%} spam")

    print("Splitting train/test (75/25, stratified)...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=RANDOM_STATE, stratify=y
    )

    print("Fitting TF-IDF transformer on training counts...")
    tfidf = TfidfTransformer()
    X_train_tfidf = tfidf.fit_transform(X_train)
    X_test_tfidf = tfidf.transform(X_test)

    ARTIFACT_DIR.mkdir(exist_ok=True)

    models = build_models()
    test_predictions = {}
    metrics = {}
    confusions = {}

    for name, model in models.items():
        print(f"Training {name}...")
        t0 = time.time()
        model.fit(X_train_tfidf, y_train)
        elapsed = time.time() - t0

        preds = model.predict(X_test_tfidf)
        test_predictions[name] = preds

        metrics[name] = {
            "accuracy": round(accuracy_score(y_test, preds) * 100, 2),
            "precision": round(precision_score(y_test, preds) * 100, 2),
            "recall": round(recall_score(y_test, preds) * 100, 2),
            "f1": round(f1_score(y_test, preds) * 100, 2),
            "train_seconds": round(elapsed, 3),
        }
        cm = confusion_matrix(y_test, preds).tolist()
        confusions[name] = cm

        joblib.dump(model, ARTIFACT_DIR / f"model_{name}.joblib")
        print(f"  acc={metrics[name]['accuracy']}  "
              f"prec={metrics[name]['precision']}  "
              f"rec={metrics[name]['recall']}  "
              f"f1={metrics[name]['f1']}  "
              f"({elapsed:.2f}s)")

    print("Computing majority-vote ensemble on test set...")
    ensemble_preds = majority_vote(test_predictions)
    metrics["ensemble"] = {
        "accuracy": round(accuracy_score(y_test, ensemble_preds) * 100, 2),
        "precision": round(precision_score(y_test, ensemble_preds) * 100, 2),
        "recall": round(recall_score(y_test, ensemble_preds) * 100, 2),
        "f1": round(f1_score(y_test, ensemble_preds) * 100, 2),
        "train_seconds": None,
    }
    confusions["ensemble"] = confusion_matrix(y_test, ensemble_preds).tolist()
    print(f"  ENSEMBLE acc={metrics['ensemble']['accuracy']}  "
          f"prec={metrics['ensemble']['precision']}  "
          f"rec={metrics['ensemble']['recall']}  "
          f"f1={metrics['ensemble']['f1']}")

    joblib.dump(tfidf, ARTIFACT_DIR / "vectorizer.joblib")
    joblib.dump(feature_cols, ARTIFACT_DIR / "feature_columns.joblib")

    with open(ARTIFACT_DIR / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    with open(ARTIFACT_DIR / "confusion_matrices.json", "w") as f:
        json.dump(confusions, f, indent=2)

    print(f"\nAll artifacts saved to {ARTIFACT_DIR}")
    print("\n--- Final comparison table ---")
    print(f"{'Model':<10}{'Accuracy':>10}{'Precision':>11}{'Recall':>9}{'F1':>8}")
    for name, m in metrics.items():
        print(f"{name:<10}{m['accuracy']:>10}{m['precision']:>11}"
              f"{m['recall']:>9}{m['f1']:>8}")


if __name__ == "__main__":
    main()
