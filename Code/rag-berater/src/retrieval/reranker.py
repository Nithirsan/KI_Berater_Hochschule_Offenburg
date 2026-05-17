"""Cross-Encoder Re-Ranking mit BGE-Reranker-v2-m3.

Designentscheidungen:
- ``device`` wird explizit ermittelt (``cuda`` falls verfuegbar, sonst ``cpu``).
  Damit bekommen wir auf Laptops ohne GPU keine ueberraschend langsame
  ``meta``-Initialisierung und auf Maschinen mit CUDA automatisch den Speed-Up.
- ``warmup()`` kann beim App-Start aufgerufen werden, damit der erste
  Live-Request nicht ploetzlich 5-15s zusaetzliche Init-Zeit hat.
- ``is_loaded()`` erlaubt der UI, einen einmaligen Status "Reranker laden..."
  anzuzeigen, statt nur "Re-Ranking (Cross-Encoder)...".
"""
from __future__ import annotations

from dataclasses import replace
from functools import lru_cache

from ..vectorstore import RetrievedChunk


_RERANKER_MODEL = "BAAI/bge-reranker-v2-m3"


def _detect_device() -> str:
    """``cuda`` falls verfuegbar, sonst ``cpu``. Schluckt Import-Fehler."""
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda"
    except Exception:  # noqa: BLE001
        pass
    return "cpu"


@lru_cache(maxsize=1)
def _get_reranker():
    """Initialisiert den Cross-Encoder einmalig."""
    from sentence_transformers import CrossEncoder

    return CrossEncoder(_RERANKER_MODEL, max_length=512, device=_detect_device())


def is_loaded() -> bool:
    """True, wenn das Modell bereits im Cache ist (kein neuer Init noetig)."""
    return _get_reranker.cache_info().currsize > 0


def warmup() -> None:
    """Laedt das Modell sofort (statt lazy beim ersten Request).

    Idempotent dank ``lru_cache``: Mehrfachaufrufe sind no-ops.
    """
    _get_reranker()


def rerank(
    query: str,
    candidates: list[RetrievedChunk],
    top_n: int = 5,
) -> list[RetrievedChunk]:
    if not candidates:
        return candidates
    model = _get_reranker()
    pairs = [(query, c.document.text) for c in candidates]
    scores = model.predict(pairs, show_progress_bar=False).tolist()
    out = [replace(c, rerank_score=float(s)) for c, s in zip(candidates, scores)]
    out.sort(key=lambda x: (x.rerank_score or 0.0), reverse=True)
    return out[:top_n]
