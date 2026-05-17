"""Pipeline 3 – Optimiertes RAG.

Orchestriert (per Toggle ein-/ausschaltbar):
1. Multi-Facet-Retrieval (Facet-Klassifikator + gefilterte Vektorsuche)  [3]
2. Query-Aware Re-Weighting (Boosts via Modul-/Semester-Match)            [4]
3. Cross-Encoder Re-Ranking (BGE-Reranker-v2-m3)                          [-]
4. Iteratives CoT-Retrieval (Sub-Queries via LLM)                         [5]
5. Strukturiertes Prompting (Prompt-Programming)                          [6]

Sind alle Toggles aus, verhält sich die Pipeline ungefähr wie das
Standard-RAG (allerdings auf dem feiner gechunkten Datensatz).
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Iterator

from ..llm import LLMClient
from ..prompts import (
    CITATION_REINFORCEMENT,
    OPTIMIZED_RAG_SYSTEM,
    STANDARD_RAG_SYSTEM,
    build_optimized_user_prompt,
    build_standard_user_prompt,
)
from ..retrieval import facet_classifier, hyde as hyde_mod, query_aware, query_rewriter
from ..retrieval.cot_loop import iterative_retrieve
from ..vectorstore import RetrievedChunk, VectorStore
from .base import ChatMessage, PipelineTrace, StreamEvent
from .shared_settings import SharedRAGSettings


@dataclass
class OptimizedSettings:
    """Toggles aus dem Settings-Modal in der UI."""

    multi_facet: bool = True
    query_aware: bool = True
    rerank: bool = True
    cot: bool = True
    structured_prompt: bool = True
    query_rewrite: bool = True
    query_rewrite_use_kb: bool = True
    query_rewrite_max_subqueries: int = 4
    hyde: bool = False
    top_k_initial: int = 20
    top_n_final: int = 5
    cot_max_steps: int = 3

    def to_dict(self) -> dict:
        return {
            "multi_facet": self.multi_facet,
            "query_aware": self.query_aware,
            "rerank": self.rerank,
            "cot": self.cot,
            "structured_prompt": self.structured_prompt,
            "query_rewrite": self.query_rewrite,
            "query_rewrite_use_kb": self.query_rewrite_use_kb,
            "query_rewrite_max_subqueries": self.query_rewrite_max_subqueries,
            "hyde": self.hyde,
            "top_k_initial": self.top_k_initial,
            "top_n_final": self.top_n_final,
            "cot_max_steps": self.cot_max_steps,
        }

    @classmethod
    def for_paper(cls) -> OptimizedSettings:
        """Preset passend zur Hausarbeit: Hebel [3][5][6] + Re-Rank; ohne Query-Rewrite/HyDE."""
        return cls(
            multi_facet=True,
            query_aware=True,
            rerank=True,
            cot=True,
            structured_prompt=True,
            query_rewrite=False,
            query_rewrite_use_kb=False,
            query_rewrite_max_subqueries=4,
            hyde=False,
            top_k_initial=20,
            top_n_final=5,
            cot_max_steps=3,
        )


class OptimizedRAGPipeline:
    name = "Optimiertes RAG"

    def __init__(
        self,
        llm: LLMClient,
        store: VectorStore,
        settings: OptimizedSettings,
        shared: SharedRAGSettings | None = None,
    ):
        self.llm = llm
        self.store = store
        self.settings = settings
        self.shared = shared or SharedRAGSettings()

    # ------------------------------------------------------------------ stream
    def stream(
        self,
        question: str,
        history: list[ChatMessage],
        model: str,
    ) -> Iterator[StreamEvent]:
        s = self.settings
        sh = self.shared
        trace = PipelineTrace(pipeline=self.name)
        snapshot = s.to_dict()
        snapshot.update(
            {
                "corpus": "optimiert",
                "shared.top_k": sh.top_k,
                "shared.force_citations": sh.force_citations,
                "shared.score_threshold": sh.score_threshold,
            }
        )
        trace.settings_snapshot = snapshot
        t0 = time.perf_counter()

        # 0a) Query-Rewriting (LLM-basierte Umformung der Frage in eine
        # konkrete Hauptfrage + 0..N praezise Sub-Queries; optional mit
        # kuratiertem Programm-Wissen).
        rewrite_res = None
        if s.query_rewrite:
            yield StreamEvent(status="Query-Rewriting (LLM)...")
            kb_text = (
                query_rewriter.load_program_kb()
                if s.query_rewrite_use_kb
                else None
            )
            rewrite_res = query_rewriter.rewrite(
                query=question,
                llm=self.llm,
                model=model,
                history=history,
                kb_text=kb_text,
                max_subqueries=s.query_rewrite_max_subqueries,
                trace=trace.llm_trace,
            )
            trace.rewrite_result = rewrite_res

        # 0b) HyDE - hypothetische Antwort als zusaetzlicher Suchanker.
        hyde_text = ""
        if s.hyde:
            yield StreamEvent(status="HyDE-Generation...")
            hyde_text = hyde_mod.generate(
                query=question,
                llm=self.llm,
                model=model,
                trace=trace.llm_trace,
            )
            trace.hyde_text = hyde_text or None

        # 1) Multi-Facet-Klassifikation laeuft auf der ORIGINAL-Frage:
        # die Klassifikation soll die Nutzerintention abbilden, nicht die
        # umgeformte Variante.
        facets: list[str] | None = None
        facet_res = None
        if s.multi_facet:
            yield StreamEvent(status="Klassifiziere Anfrage (Multi-Facet)...")
            facet_res = facet_classifier.classify(
                query=question,
                llm=self.llm,
                model=model,
                trace=trace.llm_trace,
                history=history,
            )
            facets = facet_res.facets or None
            trace.facet = ", ".join(facet_res.facets) if facet_res.facets else None
            trace.facet_classifier_raw = facet_res.raw

        # Sammelanfragen brauchen mehr Kontext-Chunks. Auch ein Rewriter
        # mit >=2 Sub-Queries deutet auf eine Sammelanfrage hin.
        rewrite_collection = bool(rewrite_res and len(rewrite_res.sub_queries) >= 2)
        is_collection_query = rewrite_collection or (
            facet_res is not None
            and (
                "metadaten" in (facet_res.facets or [])
                or (facet_res.semester and not facet_res.modul_id)
            )
        )
        effective_top_n = s.top_n_final * 2 if is_collection_query else s.top_n_final
        effective_top_k = (
            max(s.top_k_initial, effective_top_n * 4)
            if is_collection_query
            else s.top_k_initial
        )

        # 2) Hybrid Multi-Query Vektor-Suche.
        # Wir bauen eine Liste effektiver Suchanfragen aus:
        #   - Original-Frage,
        #   - umgeformter Hauptfrage (falls Rewriter aktiv und != Original),
        #   - allen Sub-Queries des Rewriters,
        #   - hypothetischem HyDE-Text.
        yield StreamEvent(status="Vektor-Suche (Hybrid Multi-Query)...")
        if sh.score_threshold > 0.0:
            effective_top_k = max(effective_top_k, effective_top_k * 2)

        search_queries: list[tuple[str, str]] = [("original", question)]
        if rewrite_res:
            mq = rewrite_res.main_query.strip()
            if mq and mq != question.strip():
                search_queries.append(("main_rewritten", mq))
            for sq in rewrite_res.sub_queries:
                search_queries.append(("sub", sq))
        if hyde_text:
            search_queries.append(("hyde", hyde_text))

        # Pro effektiver Suchanfrage einen kleineren Pool ziehen,
        # damit die Gesamtzahl der Embedding-Calls ueberschaubar bleibt.
        per_query_k = max(8, effective_top_k // max(1, len(search_queries)))

        merged: dict[str, RetrievedChunk] = {}
        for qkind, qtext in search_queries:
            if not qtext.strip():
                continue
            hits = self.store.search(qtext, k=per_query_k, facets=facets)
            new_count = 0
            for c in hits:
                key = c.document.id
                existing = merged.get(key)
                if existing is None or c.score > existing.score:
                    if existing is None:
                        new_count += 1
                    merged[key] = c
            label = qtext if len(qtext) <= 80 else qtext[:77] + "..."
            trace.sub_query_hits[f"[{qkind}] {label}"] = new_count

        candidates = list(merged.values())
        candidates.sort(key=lambda c: c.score, reverse=True)
        # Kandidaten auf das urspruenglich angedachte Pool-Limit beschneiden,
        # damit Reranker/CoT vergleichbar arbeiten wie ohne Hybrid.
        candidates = candidates[: effective_top_k]

        if sh.score_threshold > 0.0:
            candidates = [c for c in candidates if c.score >= sh.score_threshold]

        # 3) Query-Aware Re-Weighting
        if s.query_aware and facet_res is not None:
            candidates = query_aware.reweight(candidates, facet_res, question)
            trace.query_aware_used = True

        # 4) Cross-Encoder Re-Ranking
        if s.rerank and candidates:
            from ..retrieval import reranker as bge_reranker

            # Beim allerersten Aufruf (falls warmup im app.py uebersprungen
            # wurde) braucht das Modell-Loading 5-15s - das im Status zeigen.
            if not bge_reranker.is_loaded():
                yield StreamEvent(
                    status="Lade Cross-Encoder (einmalig, ~10s)..."
                )
            yield StreamEvent(status="Re-Ranking (Cross-Encoder)...")
            candidates = bge_reranker.rerank(
                question, candidates, top_n=effective_top_n
            )
            trace.rerank_used = True
        else:
            candidates = candidates[:effective_top_n]

        # 5) Iteratives CoT-Retrieval
        if s.cot:
            yield StreamEvent(status=f"Iteratives CoT-Retrieval (max {s.cot_max_steps})...")
            candidates, cot_steps = iterative_retrieve(
                query=question,
                initial_chunks=candidates,
                llm=self.llm,
                model=model,
                store=self.store,
                max_steps=s.cot_max_steps,
                k_per_step=4,
                facets=facets,
                trace=trace.llm_trace,
            )
            trace.cot_steps = cot_steps
            # Nach CoT erneut auf top_n trimmen, falls Re-Ranker aktiv;
            # sonst alle behalten und im Prompt großzügig zeigen.
            if s.rerank and len(candidates) > effective_top_n * 2:
                from ..retrieval import reranker as bge_reranker2

                candidates = bge_reranker2.rerank(
                    question, candidates, top_n=effective_top_n * 2
                )

        # Shared Top-K als endgueltige Obergrenze: damit Standard- und
        # Optimized-Pipeline am Ende dieselbe Chunk-Anzahl in den Prompt
        # bekommen (fairer Vergleich).
        if sh.top_k and len(candidates) > sh.top_k:
            candidates = candidates[: sh.top_k]

        trace.retrieved = candidates

        # 6) Prompt-Aufbau
        cot_notes = None
        if s.cot and trace.cot_steps:
            cot_notes = "; ".join(
                f"Schritt {st.step}: '{st.sub_query}' (+{len(st.new_chunks)} Treffer)"
                for st in trace.cot_steps
            )

        if s.structured_prompt:
            system = OPTIMIZED_RAG_SYSTEM
            user_prompt = build_optimized_user_prompt(
                question,
                candidates,
                facet=trace.facet,
                cot_notes=cot_notes,
            )
        else:
            system = STANDARD_RAG_SYSTEM
            user_prompt = build_standard_user_prompt(question, candidates)

        if sh.force_citations:
            system = system + CITATION_REINFORCEMENT

        messages: list[dict] = [{"role": "system", "content": system}]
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
