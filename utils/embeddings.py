"""Embedding & FAISS vector search with deterministic zero-network fallback."""

from __future__ import annotations

import logging
from typing import Iterable

import faiss
import numpy as np
from sklearn.feature_extraction.text import HashingVectorizer

from utils.config import get_settings

logger = logging.getLogger(__name__)

EMBEDDING_DIM = 384


class EmbeddingIndex:
    """Manages text embeddings and a FAISS inner-product index."""

    def __init__(self, backend: str | None = None, model_name: str | None = None) -> None:
        settings = get_settings()
        self.backend_pref = (backend or settings.embedding_backend).lower()
        self.model_name = model_name or settings.embedding_model
        self._st_model = None
        self._st_attempted = False
        self._active_backend = "local_hashing"
        self._hasher = HashingVectorizer(
            n_features=EMBEDDING_DIM,
            analyzer="word",
            ngram_range=(1, 2),
            alternate_sign=False,
            norm="l2",
        )
        self._char_hasher = HashingVectorizer(
            n_features=EMBEDDING_DIM,
            analyzer="char_wb",
            ngram_range=(3, 4),
            alternate_sign=False,
            norm="l2",
        )
        self.dim = EMBEDDING_DIM
        self.index = faiss.IndexFlatIP(self.dim)
        self.id_map: list[int] = []

    @property
    def active_backend(self) -> str:
        self._ensure_backend()
        return self._active_backend

    def _ensure_backend(self) -> None:
        if self._st_attempted or self.backend_pref == "local":
            return
        self._st_attempted = True
        try:
            from sentence_transformers import SentenceTransformer

            self._st_model = SentenceTransformer(self.model_name, local_files_only=True)
            test_vec = self._st_model.encode(["probe"], normalize_embeddings=True)
            self.dim = int(test_vec.shape[1])
            if self.index.d != self.dim:
                self.index = faiss.IndexFlatIP(self.dim)
                self.id_map.clear()
            self._active_backend = f"sentence_transformers:{self.model_name}"
        except Exception as exc:
            logger.info(
                "Using local deterministic embedding fallback (sentence-transformers unavailable locally: %s)",
                exc,
            )
            self._st_model = None
            self._active_backend = "local_hashing"

    def encode(self, texts: Iterable[str]) -> np.ndarray:
        text_list = [t if t else "" for t in texts]
        if not text_list:
            return np.zeros((0, self.dim), dtype=np.float32)

        self._ensure_backend()
        if self._st_model is not None:
            vecs = self._st_model.encode(text_list, normalize_embeddings=True)
            return np.asarray(vecs, dtype=np.float32)

        word_vecs = self._hasher.transform(text_list).toarray().astype(np.float32)
        char_vecs = self._char_hasher.transform(text_list).toarray().astype(np.float32)
        combined = 0.70 * word_vecs + 0.30 * char_vecs
        norms = np.linalg.norm(combined, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1.0, norms)
        return (combined / norms).astype(np.float32)

    def similarity(self, text_a: str, text_b: str) -> float:
        vecs = self.encode([text_a, text_b])
        score = float(np.dot(vecs[0], vecs[1]))
        return max(0.0, min(1.0, score))

    def rebuild(self, items: list[tuple[int, str]]) -> None:
        """Rebuild FAISS index from (memory_id, text) tuples."""
        self._ensure_backend()
        self.index = faiss.IndexFlatIP(self.dim)
        self.id_map = []
        if not items:
            return
        ids = [item[0] for item in items]
        texts = [item[1] for item in items]
        vecs = self.encode(texts)
        self.index.add(vecs)
        self.id_map = ids

    def add(self, memory_id: int, text: str) -> None:
        vec = self.encode([text])
        self.index.add(vec)
        self.id_map.append(memory_id)

    def search(self, query_text: str, top_k: int = 8) -> list[tuple[int, float]]:
        if not self.id_map:
            return []
        k = min(top_k, len(self.id_map))
        q_vec = self.encode([query_text])
        scores, indices = self.index.search(q_vec, k)
        results: list[tuple[int, float]] = []
        for idx, score in zip(indices[0], scores[0]):
            if idx < 0 or idx >= len(self.id_map):
                continue
            results.append((self.id_map[idx], max(0.0, min(1.0, float(score)))))
        return results
