"""Query-Aware Re-Weighting nach Erkenntnissen aus [4].

Boost-Score für Treffer, deren Metadaten zur erkannten Intent passen
(Semester-Match, Modul-ID-Match, Personen-/Begriffsmatch).
"""
from __future__ import annotations

from dataclasses import replace

from ..vectorstore import RetrievedChunk
from .facet_classifier import FacetResult


def reweight(
    candidates: list[RetrievedChunk],
    facet_result: FacetResult,
    query: str,
) -> list[RetrievedChunk]:
    """Liefert eine **neu sortierte** Liste mit Score-Boosts."""
    q_low = query.lower()
    boosted: list[RetrievedChunk] = []
    for c in candidates:
        meta = c.document.metadata or {}
        score = c.score
        bonus = 0.0

        if facet_result.semester and str(meta.get("semester")) == facet_result.semester:
            bonus += 0.10
        if facet_result.modul_id and str(meta.get("modul_id", "")).upper() == facet_result.modul_id.upper():
            bonus += 0.20

        modul_name = str(meta.get("modul_name", "")).lower()
        if modul_name and modul_name in q_low:
            bonus += 0.08

        # Direkter Modulcode-Hit im Text (z.B. "AI-13" im User-Query und im Chunk-Text)
        if facet_result.modul_id and facet_result.modul_id.upper() in c.document.text.upper():
            bonus += 0.05

        new_score = score + bonus
        boosted.append(replace(c, score=new_score))

    boosted.sort(key=lambda x: x.score, reverse=True)
    return boosted
