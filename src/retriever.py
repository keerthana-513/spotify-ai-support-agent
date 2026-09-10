"""
Historical Support Resolution Retriever.
Retrieves verified customer support resolutions from historical data using
either Dense Semantic Embeddings (SentenceTransformers) or Lexical TF-IDF / Jaccard similarity.
Strictly isolates evaluation set IDs to prevent benchmark leakage.
"""
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

import numpy as np

from src.config import (
    DATA_DIR,
    EMBEDDING_MODEL_NAME,
    HISTORICAL_KB_FILE,
)

logger = logging.getLogger(__name__)


class HistoricalRetriever:
    """
    Dense Semantic Retriever over historical @SpotifyCares resolutions.
    """

    def __init__(
        self,
        kb_path: Optional[Path] = None,
        exclude_ids: Optional[Set[str]] = None,
        model_name: str = EMBEDDING_MODEL_NAME,
    ):
        self.kb_path = kb_path or HISTORICAL_KB_FILE
        self.exclude_ids = exclude_ids or set()
        self.model_name = model_name
        self.kb_entries: List[Dict[str, Any]] = []
        self.kb_embeddings: Optional[np.ndarray] = None
        self._encoder = None
        self._load_and_index()

    @property
    def encoder(self):
        if self._encoder is None:
            from sentence_transformers import SentenceTransformer
            self._encoder = SentenceTransformer(self.model_name)
        return self._encoder

    def _load_and_index(self):
        if not self.kb_path.exists():
            logger.warning(f"Knowledge base file not found at {self.kb_path}")
            return

        with open(self.kb_path, "r", encoding="utf-8") as f:
            raw_entries = json.load(f)

        # Filter out any held-out evaluation IDs to guarantee zero data leakage
        self.kb_entries = [e for e in raw_entries if str(e.get("id")) not in self.exclude_ids]

        if self.kb_entries:
            queries = [e["customer_query"] for e in self.kb_entries]
            self.kb_embeddings = self.encoder.encode(queries, show_progress_bar=False, normalize_embeddings=True)
            logger.info(f"Retriever indexed {len(self.kb_entries)} historical resolutions (excluded {len(raw_entries) - len(self.kb_entries)} test IDs).")

    def retrieve(self, query_text: str, top_k: int = 3) -> List[Dict[str, Any]]:
        """
        Retrieves the top-k most semantically relevant historical resolutions.
        Returns a list of dicts with keys:
        - customer_message: historical customer inquiry
        - historical_reply: verified support resolution
        - similarity: float cosine similarity score (0.0 - 1.0)
        - id: historical conversation ID
        """
        if self.kb_embeddings is None or len(self.kb_entries) == 0 or not query_text.strip():
            return []

        q_emb = self.encoder.encode([query_text.strip()], show_progress_bar=False, normalize_embeddings=True)
        scores = np.dot(self.kb_embeddings, q_emb.T).flatten()
        top_indices = np.argsort(-scores)[:top_k]

        results = []
        for idx in top_indices:
            entry = self.kb_entries[idx]
            sim = float(scores[idx])
            results.append({
                "id": entry.get("id", ""),
                "customer_message": entry.get("customer_query", ""),
                "customer_query": entry.get("customer_query", ""),
                "historical_reply": entry.get("historical_reply", ""),
                "similarity": round(max(0.0, sim), 4),
                "score": round(max(0.0, sim), 4),
            })

        return results


class LexicalRetriever:
    """
    Simple Lexical Jaccard / Token Overlap Retriever for Baseline 2.
    """

    def __init__(self, kb_path: Optional[Path] = None, exclude_ids: Optional[Set[str]] = None):
        self.kb_path = kb_path or HISTORICAL_KB_FILE
        self.exclude_ids = exclude_ids or set()
        self.kb_entries: List[Dict[str, Any]] = []
        self._load()

    def _load(self):
        if self.kb_path.exists():
            with open(self.kb_path, "r", encoding="utf-8") as f:
                raw_entries = json.load(f)
            self.kb_entries = [e for e in raw_entries if str(e.get("id")) not in self.exclude_ids]

    def retrieve(self, query_text: str, top_k: int = 3) -> List[Dict[str, Any]]:
        if not self.kb_entries or not query_text.strip():
            return []

        import re
        q_words = set(re.findall(r"\w+", query_text.lower()))
        scored = []
        for entry in self.kb_entries:
            e_words = set(re.findall(r"\w+", entry.get("customer_query", "").lower()))
            inter = len(q_words.intersection(e_words))
            union = len(q_words.union(e_words)) or 1
            jaccard = inter / union
            scored.append((jaccard, entry))

        scored.sort(key=lambda x: -x[0])
        results = []
        for jaccard, entry in scored[:top_k]:
            results.append({
                "id": entry.get("id", ""),
                "customer_message": entry.get("customer_query", ""),
                "customer_query": entry.get("customer_query", ""),
                "historical_reply": entry.get("historical_reply", ""),
                "similarity": round(float(jaccard), 4),
                "score": round(float(jaccard), 4),
            })
        return results
