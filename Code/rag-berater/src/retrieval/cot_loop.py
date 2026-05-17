"""Iteratives CoT-geführtes Retrieval (Trivedi et al. 2023, [5]).

Der Loop wechselt schrittweise zwischen
1. Reasoning (LLM formuliert die nächste Sub-Query) und
2. Retrieval (zusätzliche Chunks aus dem Vector-Store)
bis das LLM "STOP" antwortet oder ``max_steps`` erreicht ist.

Die zurückgelieferten Chunks sind eindeutig (per Document-ID dedupliziert)
und enthalten die ursprünglichen Vektorscores.
"""
from __future__ import annotations

from typing import Iterable

from ..llm import LLMClient, LLMTrace
from ..prompts import COT_PLANNER_SYSTEM
from ..vectorstore import RetrievedChunk, VectorStore
from ..pipelines.base import CoTStep


def _summarize_chunks(chunks: Iterable[RetrievedChunk], limit: int = 6) -> str:
    parts = []
    for c in list(chunks)[:limit]:
        meta = c.document.metadata or {}
        ident = (
            meta.get("modul_id")
            or meta.get("filename")
            or c.document.source
        )
        snippet = c.document.text.strip().replace("\n", " ")[:240]
        parts.append(f"- [{ident}] {snippet}...")
    return "\n".join(parts)


def iterative_retrieve(
    query: str,
    initial_chunks: list[RetrievedChunk],
    llm: LLMClient,
    model: str,
    store: VectorStore,
    max_steps: int = 3,
    k_per_step: int = 4,
    facets: list[str] | None = None,
    trace: LLMTrace | None = None,
) -> tuple[list[RetrievedChunk], list[CoTStep]]:
    """Erweitert ``initial_chunks`` um iterativ nachgeladene Treffer."""
    seen_ids: set[str] = {c.document.id for c in initial_chunks}
    accumulated: list[RetrievedChunk] = list(initial_chunks)
    cot_steps: list[CoTStep] = []

    for step in range(1, max_steps + 1):
        context_summary = _summarize_chunks(accumulated)
        planner_messages = [
            {"role": "system", "content": COT_PLANNER_SYSTEM},
            {
                "role": "user",
                "content": (
                    f"Ursprüngliche Frage: {query}\n\n"
                    f"Bisher gefundene Auszüge:\n{context_summary or '(keine)'}\n\n"
                    "Was ist die nächste sinnvolle Suchanfrage, "
                    "um die Frage vollständig zu beantworten? "
                    "Antworte nur mit der Suchanfrage oder STOP."
                ),
            },
        ]
        sub_query, usage = llm.complete(
            messages=planner_messages,
            model=model,
            temperature=0.0,
            max_tokens=64,
        )
        if trace is not None:
            trace.add(usage)
        sub_query = sub_query.strip().strip('"').strip("'")
        if not sub_query or sub_query.upper().startswith("STOP"):
            break

        new_results = store.search(sub_query, k=k_per_step, facets=facets)
        new_unique = [c for c in new_results if c.document.id not in seen_ids]
        for c in new_unique:
            seen_ids.add(c.document.id)
        accumulated.extend(new_unique)

        cot_steps.append(CoTStep(step=step, sub_query=sub_query, new_chunks=new_unique))

        if not new_unique:
            # Wenn nichts Neues mehr kommt, früh abbrechen.
            break

    return accumulated, cot_steps
