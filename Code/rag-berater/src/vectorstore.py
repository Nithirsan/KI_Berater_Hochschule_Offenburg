"""FAISS-basierter Vektorspeicher mit Persistenz und Facetten-Filter.

Vorgehen:
- Eingabe ist eine Liste von ``Document``-Dicts mit Feldern
  ``id``, ``text``, ``source`` (relativer Pfad), ``facet``, ``metadata``.
- Embeddings werden L2-normiert; FAISS-IndexFlatIP -> Kosinus-Ähnlichkeit.
- ``search()`` unterstützt einen optionalen Facetten-Filter
  (für das Multi-Facet-Retrieval des optimierten Pipelines).
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

import faiss
import numpy as np

from .embeddings import BaseEmbedder


@dataclass
class Document:
    id: str
    text: str
    source: str  # Datei-Pfad relativ zur Datenwurzel
    facet: str = "all"
    metadata: dict = field(default_factory=dict)


@dataclass
class RetrievedChunk:
    document: Document
    score: float  # Kosinus-Ähnlichkeit (höher = besser)
    rerank_score: float | None = None  # vom Cross-Encoder, falls verwendet


class VectorStore:
    """Kapselt einen FAISS-IndexFlatIP + die zugehörige Dokumentliste."""

    INDEX_FILE = "index.faiss"
    META_FILE = "chunks.json"

    def __init__(self, embedder: BaseEmbedder):
        self.embedder = embedder
        self.index: faiss.Index | None = None
        self.docs: list[Document] = []

    # ------------------------------------------------------------------ build
    def build(self, docs: Sequence[Document]) -> None:
        if not docs:
            raise ValueError("Keine Dokumente zum Indexieren übergeben.")
        texts = [d.text for d in docs]
        vecs = self.embedder.embed_documents(texts)
        if vecs.shape[1] != self.embedder.dim:
            # Manche OpenAI-Antworten liefern abweichende Dimensionen wenn dim-Param fehlt.
            self.embedder.dim = vecs.shape[1]
        index = faiss.IndexFlatIP(vecs.shape[1])
        index.add(vecs)
        self.index = index
        self.docs = list(docs)

    # ------------------------------------------------------------------ persist
    def save(self, folder: Path) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        if self.index is None:
            raise RuntimeError("Index ist leer, kann nicht gespeichert werden.")
        faiss.write_index(self.index, str(folder / self.INDEX_FILE))
        with open(folder / self.META_FILE, "w", encoding="utf-8") as f:
            json.dump([asdict(d) for d in self.docs], f, ensure_ascii=False, indent=2)

    @classmethod
    def load(cls, folder: Path, embedder: BaseEmbedder) -> "VectorStore":
        idx_path = folder / cls.INDEX_FILE
        meta_path = folder / cls.META_FILE
        if not idx_path.exists() or not meta_path.exists():
            raise FileNotFoundError(f"Kein Index unter {folder}")
        store = cls(embedder)
        store.index = faiss.read_index(str(idx_path))
        with open(meta_path, "r", encoding="utf-8") as f:
            store.docs = [Document(**d) for d in json.load(f)]
        return store

    @classmethod
    def load_or_build(
        cls,
        folder: Path,
        embedder: BaseEmbedder,
        docs_factory,
    ) -> "VectorStore":
        try:
            return cls.load(folder, embedder)
        except FileNotFoundError:
            store = cls(embedder)
            store.build(docs_factory())
            store.save(folder)
            return store

    # ------------------------------------------------------------------ search
    def search(
        self,
        query: str,
        k: int = 5,
        facets: Iterable[str] | None = None,
    ) -> list[RetrievedChunk]:
        """Nächste-Nachbar-Suche mit optionalem Facetten-Filter."""
        if self.index is None:
            raise RuntimeError("VectorStore ist leer.")

        qv = self.embedder.embed_query(query).astype(np.float32).reshape(1, -1)
        # Buffer, falls wir nach Facette filtern müssen
        k_search = k * 6 if facets else k
        k_search = min(k_search, self.index.ntotal)
        scores, idxs = self.index.search(qv, k_search)

        results: list[RetrievedChunk] = []
        facet_set = set(facets) if facets else None
        for score, idx in zip(scores[0].tolist(), idxs[0].tolist()):
            if idx < 0 or idx >= len(self.docs):
                continue
            doc = self.docs[idx]
            if facet_set is not None and doc.facet not in facet_set:
                continue
            results.append(RetrievedChunk(document=doc, score=float(score)))
            if len(results) >= k:
                break
        return results

    @property
    def size(self) -> int:
        return len(self.docs)

    @property
    def facet_distribution(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for d in self.docs:
            out[d.facet] = out.get(d.facet, 0) + 1
        return out
