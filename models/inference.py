"""
Inference-only module. Loads pre-trained artifacts from disk and exposes
a single entry point for classifying new text. Deliberately has zero
dependency on train.py at runtime -- the app should never need to retrain
just to serve a prediction.
"""

import json
import re
from pathlib import Path

import joblib
import numpy as np

HERE = Path(__file__).resolve().parent
ARTIFACT_DIR = HERE / "artifacts"

MODEL_ORDER = ["nb", "lr", "rf", "knn", "svm"]
MODEL_LABELS = {
    "nb": "Naive Bayes",
    "lr": "Logistic Regression",
    "rf": "Random Forest",
    "knn": "K-Nearest Neighbors",
    "svm": "Support Vector Machine",
}


class SpamClassifier:
    """
    Wraps the trained models + vectorizer. Converts free text into the
    same 3000-word count representation the models were trained on,
    via simple tokenization against the saved vocabulary (lowercase,
    strip punctuation, count matches). This is necessarily a simplified
    re-derivation of the feature space, since the original vocabulary
    list (not the original tokenizer/stemmer settings) is all that was
    preserved from the source dataset.
    """

    def __init__(self):
        if not (ARTIFACT_DIR / "vectorizer.joblib").exists():
            raise FileNotFoundError(
                f"No trained artifacts found in {ARTIFACT_DIR}. "
                "Run `python models/train.py` first."
            )

        self.vectorizer = joblib.load(ARTIFACT_DIR / "vectorizer.joblib")
        self.feature_columns = joblib.load(ARTIFACT_DIR / "feature_columns.joblib")
        self.vocab_index = {word: i for i, word in enumerate(self.feature_columns)}

        self.models = {
            name: joblib.load(ARTIFACT_DIR / f"model_{name}.joblib")
            for name in MODEL_ORDER
        }

        with open(ARTIFACT_DIR / "metrics.json") as f:
            self.metrics = json.load(f)

    def text_to_counts(self, text: str) -> np.ndarray:
        """Tokenize input text and count occurrences against the known vocabulary."""
        tokens = re.findall(r"[a-zA-Z']+", text.lower())
        counts = np.zeros((1, len(self.feature_columns)), dtype=np.float64)
        for tok in tokens:
            idx = self.vocab_index.get(tok)
            if idx is not None:
                counts[0, idx] += 1
        matched = sum(1 for tok in tokens if tok in self.vocab_index)
        return counts, len(tokens), matched

    def classify(self, text: str) -> dict:
        if not text or not text.strip():
            raise ValueError("Cannot classify empty text.")

        counts, total_tokens, matched_tokens = self.text_to_counts(text)
        tfidf_vec = self.vectorizer.transform(counts)

        per_model = {}
        spam_votes = 0
        for name, model in self.models.items():
            pred = int(model.predict(tfidf_vec)[0])
            proba = model.predict_proba(tfidf_vec)[0]
            spam_prob = float(proba[1]) * 100
            per_model[name] = {
                "label": MODEL_LABELS[name],
                "prediction": "Spam" if pred == 1 else "Not Spam",
                "spam_probability": round(spam_prob, 1),
            }
            spam_votes += pred

        ensemble_label = "Spam" if spam_votes >= 3 else "Not Spam"
        agreement = max(spam_votes, len(self.models) - spam_votes)

        return {
            "ensemble_prediction": ensemble_label,
            "spam_votes": spam_votes,
            "total_models": len(self.models),
            "agreement_pct": round((agreement / len(self.models)) * 100, 1),
            "per_model": per_model,
            "diagnostics": {
                "total_tokens": total_tokens,
                "matched_vocabulary_tokens": matched_tokens,
                "vocabulary_coverage_pct": (
                    round((matched_tokens / total_tokens) * 100, 1)
                    if total_tokens else 0.0
                ),
            },
        }


_classifier_instance = None


def get_classifier() -> SpamClassifier:
    """Lazy singleton so Streamlit doesn't reload artifacts on every interaction."""
    global _classifier_instance
    if _classifier_instance is None:
        _classifier_instance = SpamClassifier()
    return _classifier_instance
