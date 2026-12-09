import json
from datetime import datetime, timezone
from time import perf_counter
from uuid import uuid4

import joblib
import pandas as pd
import sklearn
from sklearn.svm import LinearSVC

from spam_model_export.preprocessing import clean_text, extract_features

from .config import EXPORT


class Predictor:
    def __init__(self):
        self.metadata = json.loads((EXPORT / "model_metadata.json").read_text(encoding="utf-8"))
        if sklearn.__version__ != self.metadata["sklearn_version"]:
            raise RuntimeError("Install the scikit-learn version recorded in the model export.")
        self.pipeline = joblib.load(EXPORT / "spam_pipeline.joblib")
        transformer, model = (step for _, step in self.pipeline.steps)
        vectorizer = transformer.named_transformers_["tfidf"]
        stats = list(extract_features(""))
        expected_columns = ["cleaned_text", *stats]
        checks = (
            isinstance(model, LinearSVC),
            model.C == self.metadata["hyperparameters"]["C"],
            list(model.classes_) == [0, 1],
            self.metadata["class_mapping"] == {"0": "Ham", "1": "Spam"},
            list(self.pipeline.feature_names_in_) == expected_columns,
            transformer.transformers_[0][2] == "cleaned_text",
            list(transformer.transformers_[1][2]) == stats,
            vectorizer.ngram_range == (1, 2),
            len(vectorizer.vocabulary_) == self.metadata["tfidf_features"],
            len(stats) == self.metadata["statistical_features"],
            model.n_features_in_ == self.metadata["total_features"] == len(vectorizer.vocabulary_) + len(stats),
        )
        if not all(checks):
            raise RuntimeError("The fitted pipeline does not match the export metadata.")
        self.infer(["Local model startup check"])

    def infer(self, texts):
        start = perf_counter()
        rows = [{"cleaned_text": clean_text(text), **extract_features(text)} for text in texts]
        frame = pd.DataFrame(rows)
        scores = self.pipeline.decision_function(frame)
        # LinearSVC uses the positive class only when the binary margin is above zero.
        elapsed = (perf_counter() - start) * 1000 / len(rows)
        return scores, rows, elapsed

    def predict(self, texts, source):
        scores, rows, elapsed = self.infer(texts)
        timestamp = datetime.now(timezone.utc).isoformat()
        return [
            {
                "prediction_id": str(uuid4()),
                "timestamp": timestamp,
                "predicted_class": self.metadata["class_mapping"][str(int(score > 0))],
                "decision_score": float(score),
                "processing_ms": elapsed,
                "char_count": row["char_count"],
                "word_count": row["word_count"],
                "source": source,
                "model_version": self.metadata["model_version"],
            }
            for score, row in zip(scores, rows, strict=True)
        ]
