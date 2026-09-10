"""
Intent Classification Models:
1. TrivialBaselineClassifier (Majority class baseline)
2. SimpleTFIDFClassifier (TF-IDF + Logistic Regression baseline)
3. SemanticIntentClassifier (SentenceTransformer embeddings + calibrated classifier)
"""
import logging
import pickle
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from src.config import (
    BASE_DIR,
    DATA_DIR,
    EMBEDDING_MODEL_NAME,
    INTENT_DEFINITIONS,
    IntentType,
)

logger = logging.getLogger(__name__)


class TrivialBaselineClassifier:
    """
    Trivial Baseline 1:
    Always predicts the majority intent (TECHNICAL_APP_CRASH) with constant confidence.
    """

    def __init__(self, majority_intent: IntentType = IntentType.TECHNICAL_APP_CRASH):
        self.majority_intent = majority_intent

    def fit(self, texts: List[str], labels: List[str]):
        # Finds empirical mode if labels provided
        if labels:
            vals, counts = np.unique(labels, return_counts=True)
            self.majority_intent = IntentType(vals[np.argmax(counts)])
        return self

    def predict(self, text: str) -> Tuple[IntentType, float]:
        return self.majority_intent, 0.50

    def predict_batch(self, texts: List[str]) -> List[Tuple[IntentType, float]]:
        return [self.predict(t) for t in texts]


class SimpleTFIDFClassifier:
    """
    Simple Baseline 2:
    TF-IDF (1-2 ngrams) + Logistic Regression with L2 regularization.
    """

    def __init__(self, model_path: Optional[Path] = None):
        self.vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            max_features=5000,
            sublinear_tf=True,
            stop_words="english",
        )
        self.clf = LogisticRegression(C=1.0, max_iter=500, class_weight="balanced", random_state=42)
        self.is_fitted = False
        self.model_path = model_path or (DATA_DIR / "tfidf_intent_model.pkl")

    def fit(self, texts: List[str], labels: List[str]):
        X = self.vectorizer.fit_transform(texts)
        self.clf.fit(X, labels)
        self.is_fitted = True
        self.save()
        return self

    def predict(self, text: str) -> Tuple[IntentType, float]:
        if not self.is_fitted:
            self.load()
        X = self.vectorizer.transform([text])
        probs = self.clf.predict_proba(X)[0]
        max_idx = np.argmax(probs)
        pred_label = self.clf.classes_[max_idx]
        confidence = float(probs[max_idx])
        return IntentType(pred_label), confidence

    def predict_batch(self, texts: List[str]) -> List[Tuple[IntentType, float]]:
        if not self.is_fitted:
            self.load()
        X = self.vectorizer.transform(texts)
        probs = self.clf.predict_proba(X)
        max_indices = np.argmax(probs, axis=1)
        results = []
        for i, idx in enumerate(max_indices):
            results.append((IntentType(self.clf.classes_[idx]), float(probs[i, idx])))
        return results

    def save(self):
        self.model_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.model_path, "wb") as f:
            pickle.dump({"vectorizer": self.vectorizer, "clf": self.clf}, f)

    def load(self):
        if self.model_path.exists():
            with open(self.model_path, "rb") as f:
                data = pickle.load(f)
                self.vectorizer = data["vectorizer"]
                self.clf = data["clf"]
                self.is_fitted = True
        else:
            raise FileNotFoundError(f"Model not fitted and no saved model at {self.model_path}")


class SemanticIntentClassifier:
    """
    Proposed Model:
    Dense contextual embeddings (all-MiniLM-L6-v2) + calibrated Softmax Classifier.
    Leverages semantic representation to generalize across conversational rephrasings.
    """

    def __init__(self, model_path: Optional[Path] = None):
        self.model_path = model_path or (DATA_DIR / "semantic_intent_model.pkl")
        self._encoder = None
        self.clf = LogisticRegression(C=2.0, max_iter=1000, class_weight="balanced", random_state=42)
        self.is_fitted = False

    @property
    def encoder(self):
        if self._encoder is None:
            from sentence_transformers import SentenceTransformer
            self._encoder = SentenceTransformer(EMBEDDING_MODEL_NAME)
        return self._encoder

    def fit(self, texts: List[str], labels: List[str]):
        embeddings = self.encoder.encode(texts, show_progress_bar=False, normalize_embeddings=True)
        self.clf.fit(embeddings, labels)
        self.is_fitted = True
        self.save()
        return self

    def predict(self, text: str) -> Tuple[IntentType, float]:
        if not self.is_fitted:
            self.load()
        emb = self.encoder.encode([text], show_progress_bar=False, normalize_embeddings=True)
        probs = self.clf.predict_proba(emb)[0]
        max_idx = np.argmax(probs)
        pred_label = self.clf.classes_[max_idx]
        confidence = float(probs[max_idx])
        return IntentType(pred_label), confidence

    def predict_batch(self, texts: List[str]) -> List[Tuple[IntentType, float]]:
        if not self.is_fitted:
            self.load()
        embs = self.encoder.encode(texts, show_progress_bar=False, normalize_embeddings=True)
        probs = self.clf.predict_proba(embs)
        max_indices = np.argmax(probs, axis=1)
        results = []
        for i, idx in enumerate(max_indices):
            results.append((IntentType(self.clf.classes_[idx]), float(probs[i, idx])))
        return results

    def save(self):
        self.model_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.model_path, "wb") as f:
            pickle.dump(self.clf, f)

    def load(self):
        if self.model_path.exists():
            with open(self.model_path, "rb") as f:
                self.clf = pickle.load(f)
                self.is_fitted = True
        else:
            raise FileNotFoundError(f"Model not fitted and no saved model at {self.model_path}")
