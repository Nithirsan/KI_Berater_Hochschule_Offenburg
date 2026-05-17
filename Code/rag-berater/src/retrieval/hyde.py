"""HyDE - Hypothetical Document Embeddings (Gao et al. 2023).

Idee: Statt direkt mit der Frage zu suchen, generiert ein LLM zuerst
eine *plausible* Antwort, die so klingt, als waere sie aus dem
Modulhandbuch zitiert. Dieser Pseudo-Antworttext wird embedded und
liefert oft fuer kurze/vage Queries einen besseren Trefferpool, weil
er bereits dieselbe Sprache wie die Korpus-Dokumente spricht.

Wir nutzen HyDE hier als *zusaetzliche* Suchanfrage - der Pool wird
mit dem Original- und ggf. den Sub-Queries vereinigt.
"""
from __future__ import annotations

from ..llm import LLMClient, LLMTrace
from ..prompts import HYDE_SYSTEM


def generate(
    query: str,
    *,
    llm: LLMClient,
    model: str,
    trace: LLMTrace | None = None,
) -> str:
    """Erzeugt eine hypothetische Antwort zu ``query``.

    Bei jedem Fehler wird ein leerer String zurueckgegeben - die Pipeline
    behandelt das so, als waere HyDE deaktiviert (kein Crash).
    """
    messages = [
        {"role": "system", "content": HYDE_SYSTEM},
        {"role": "user", "content": query},
    ]
    try:
        text, usage = llm.complete(
            messages=messages, model=model, temperature=0.3, max_tokens=220
        )
        if trace is not None:
            trace.add(usage)
        return (text or "").strip()
    except Exception:  # noqa: BLE001
        return ""
