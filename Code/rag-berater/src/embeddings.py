"""Embedder-Abstraktion für OpenAI- und lokale BGE-M3-Modelle.

Beide Implementierungen liefern L2-normierte Vektoren als ``np.ndarray``,
sodass FAISS-IndexFlatIP automatisch eine Kosinus-Ähnlichkeit liefert.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from functools import lru_cache
from typing import Sequence

import numpy as np

from .config import OPENAI_API_KEY, get_embedding_meta


def _l2_normalize(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return matrix / norms


class BaseEmbedder(ABC):
    id: str
    dim: int

    @abstractmethod
    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        """Liefert (n, dim) float32, L2-normiert."""

    def embed_query(self, text: str) -> np.ndarray:
        """Default: identisch zu embed_documents."""
        return self.embed_documents([text])[0]


class OpenAIEmbedder(BaseEmbedder):
    """Wrapper um die OpenAI-Embedding-API (Batched)."""

    def __init__(self, model: str, dim: int):
        from openai import OpenAI

        if not OPENAI_API_KEY:
            raise RuntimeError("OPENAI_API_KEY fehlt – kann OpenAI-Embeddings nicht nutzen.")
        self.client = OpenAI(api_key=OPENAI_API_KEY)
        self.model = model
        self.dim = dim
        self.id = f"openai:{model}"

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        # OpenAI Embeddings haben Limit von ~300k Tokens pro Request.
        # Wir batchen vorsichtig in 64er-Blöcken.
        out: list[list[float]] = []
        BATCH = 64
        for i in range(0, len(texts), BATCH):
            batch = list(texts[i : i + BATCH])
            resp = self.client.embeddings.create(model=self.model, input=batch)
            out.extend([d.embedding for d in resp.data])
        arr = np.asarray(out, dtype=np.float32)
        return _l2_normalize(arr)


class BGEEmbedder(BaseEmbedder):
    """Lokales BGE-M3 über sentence-transformers."""

    def __init__(self, model: str, dim: int):
        from sentence_transformers import SentenceTransformer

        self.id = f"bge:{model}"
        self.model_name = model
        self.dim = dim
        self._model = SentenceTransformer(model)

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        vecs = self._model.encode(
            list(texts),
            batch_size=16,
            show_progress_bar=False,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        return vecs.astype(np.float32)


@lru_cache(maxsize=4)
def get_embedder(emb_id: str) -> BaseEmbedder:
    """Cached Factory – verhindert wiederholtes Laden des BGE-Modells."""
    meta = get_embedding_meta(emb_id)
    if meta["provider"] == "openai":
        return OpenAIEmbedder(model=meta["model"], dim=meta["dim"])
    if meta["provider"] == "bge":
        return BGEEmbedder(model=meta["model"], dim=meta["dim"])
    raise ValueError(f"Unbekannter Provider: {meta['provider']}")
