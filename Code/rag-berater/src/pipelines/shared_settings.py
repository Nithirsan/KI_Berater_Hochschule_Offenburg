"""Gemeinsame Einstellungen fuer Standard-RAG und Optimiertes RAG.

Diese Settings werden von beiden RAG-Pipelines geteilt, damit der
wissenschaftliche Vergleich fair bleibt:
- gleiche Top-K Anzahl der Chunks im Prompt,
- gleiche Quellen-Zitat-Pflicht,
- gleiche Score-Schwelle.

Der verwendete Korpus ist fest verdrahtet: Standard-RAG nutzt immer den
grossen Semester-Index, Optimiertes RAG immer den fein/facettierten Index
(siehe app.py). Das Feld ``dataset`` ist nur noch Legacy/Session-State und
steuert die Indexwahl nicht mehr.

Die Optimierungs-Toggles aus ``OptimizedSettings`` (Multi-Facet, Re-Rank,
CoT, ...) bleiben davon unberuehrt - das ist der eigentliche Kern des
Vergleichs.
"""
from __future__ import annotations

from dataclasses import dataclass


_DATASET_OPTIONS = ("standard", "optimiert")


@dataclass
class SharedRAGSettings:
    """Pipeline-uebergreifende Einstellungen, die in BEIDEN RAG-Chats gelten."""

    dataset: str = "standard"  # Legacy; Korpuswahl erfolgt in app.py fest.
    top_k: int = 5
    force_citations: bool = True
    score_threshold: float = 0.0

    def to_dict(self) -> dict:
        return {
            "dataset": self.dataset,
            "top_k": self.top_k,
            "force_citations": self.force_citations,
            "score_threshold": self.score_threshold,
        }


def is_valid_dataset(name: str) -> bool:
    return name in _DATASET_OPTIONS
