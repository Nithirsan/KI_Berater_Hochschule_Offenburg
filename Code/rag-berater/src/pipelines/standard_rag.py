"""Baseline-Pipeline: Klassisches Retrieve-and-Read.

Vorgehen (vgl. Fan et al. 2024 [1]):
1. Top-k Vektor-Suche im Standard-Korpus (grobe Semester-Chunks).
2. Kontext naiv in den Prompt einfuegen.
3. LLM streamt Antwort.

Bewusst keine Optimierung: keine Facetten, kein Re-Ranking, kein CoT,
kein strukturiertes Prompting. Genau das ist die Vergleichsbaseline fuer
Chat 3.

Die Pipeline akzeptiert ein ``SharedRAGSettings``-Objekt, damit Top-K,
Score-Schwelle und Quellen-Zitat-Pflicht synchron mit dem Optimierten RAG
laufen.
"""
from __future__ import annotations

import time
from typing import Iterator

from ..llm import LLMClient
from ..prompts import CITATION_REINFORCEMENT, STANDARD_RAG_SYSTEM, build_standard_user_prompt
from ..vectorstore import VectorStore
from .base import ChatMessage, PipelineTrace, StreamEvent
from .shared_settings import SharedRAGSettings


class StandardRAGPipeline:
    name = "Standard RAG"

    def __init__(
        self,
        llm: LLMClient,
        store: VectorStore,
        shared: SharedRAGSettings | None = None,
    ):
        self.llm = llm
        self.store = store
        self.shared = shared or SharedRAGSettings()

    def stream(
        self,
        question: str,
        history: list[ChatMessage],
        model: str,
    ) -> Iterator[StreamEvent]:
        s = self.shared
        trace = PipelineTrace(pipeline=self.name)
        trace.settings_snapshot = {
            "corpus": "standard",
            "top_k": s.top_k,
            "force_citations": s.force_citations,
            "score_threshold": s.score_threshold,
        }
        t0 = time.perf_counter()

        yield StreamEvent(status="Suche im Modulhandbuch...")
        # Wir fragen einen leicht groesseren Pool ab, damit nach dem
        # Score-Cutoff noch genug uebrig bleibt.
        oversampling = 2 if s.score_threshold > 0.0 else 1
        chunks = self.store.search(question, k=max(s.top_k * oversampling, s.top_k))

        if s.score_threshold > 0.0:
            chunks = [c for c in chunks if c.score >= s.score_threshold]

        chunks = chunks[: s.top_k]
        trace.retrieved = chunks

        user_prompt = build_standard_user_prompt(question, chunks)

        system_prompt = STANDARD_RAG_SYSTEM
        if s.force_citations:
            system_prompt = system_prompt + CITATION_REINFORCEMENT

        messages: list[dict] = [{"role": "system", "content": system_prompt}]
        for m in history:
            messages.append({"role": m.role, "content": m.content})
        messages.append({"role": "user", "content": user_prompt})

        yield StreamEvent(status="Generiere Antwort...")
        full: list[str] = []
        for delta, usage in self.llm.stream(messages=messages, model=model, temperature=0.2):
            if delta:
                full.append(delta)
                yield StreamEvent(delta=delta)
            else:
                trace.llm_trace.add(usage)

        trace.final_answer = "".join(full)
        trace.total_latency_ms = (time.perf_counter() - t0) * 1000.0
        yield StreamEvent(done=True, trace=trace)
