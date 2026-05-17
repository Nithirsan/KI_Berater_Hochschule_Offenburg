"""Gemeinsamer Runner für die Pipelines im Eval-Kontext.

Nicht-streamend; sammelt Antwort + Trace + Effizienz-Metriken pro Pipeline.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

from ..config import index_dir
from ..embeddings import get_embedder
from ..ingest import load_optimized_docs, load_standard_docs
from ..llm import LLMClient
from ..pipelines.base import PipelineTrace
from ..pipelines.optimized_rag import OptimizedRAGPipeline, OptimizedSettings
from ..pipelines.pure_llm import PureLLMPipeline
from ..pipelines.shared_settings import SharedRAGSettings
from ..pipelines.standard_rag import StandardRAGPipeline
from ..vectorstore import VectorStore


GOLDEN_SET_PATH = Path(__file__).parent / "golden_set.json"


@dataclass
class EvalAnswer:
    pipeline: str
    answer: str
    trace: PipelineTrace
    contexts: list[str] = field(default_factory=list)


@dataclass
class EvalResult:
    question_id: str
    question: str
    expected_answer: str
    expected_sources: list[str]
    answers: dict[str, EvalAnswer]


def load_golden_set(path: Path | None = None) -> list[dict]:
    p = path or GOLDEN_SET_PATH
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)


def build_pipelines(
    embedding_id: str,
    opt_settings: OptimizedSettings | None = None,
    shared: SharedRAGSettings | None = None,
):
    """Lädt LLM, beide Vector-Stores und alle drei Pipelines.

    Standard-RAG ist immer am groben Korpus (``standard``), Optimiertes RAG
    immer am feinen Korpus (``optimiert``), vgl. Hausarbeit.
    """
    llm = LLMClient()
    embedder = get_embedder(embedding_id)
    sh = shared or SharedRAGSettings()
    store_std = VectorStore.load_or_build(
        index_dir("standard", embedding_id), embedder, load_standard_docs
    )
    store_opt = VectorStore.load_or_build(
        index_dir("optimiert", embedding_id), embedder, load_optimized_docs
    )
    pipes = {
        "pure": PureLLMPipeline(llm),
        "standard": StandardRAGPipeline(llm, store_std, shared=sh),
        "optimized": OptimizedRAGPipeline(
            llm, store_opt, settings=opt_settings or OptimizedSettings(), shared=sh
        ),
    }
    return pipes


def run_one(pipeline, question: str, model: str) -> EvalAnswer:
    answer_parts: list[str] = []
    trace: PipelineTrace | None = None
    t0 = time.perf_counter()
    for evt in pipeline.stream(question=question, history=[], model=model):
        if evt.delta:
            answer_parts.append(evt.delta)
        if evt.done:
            trace = evt.trace
    elapsed = (time.perf_counter() - t0) * 1000.0
    if trace is None:
        trace = PipelineTrace(pipeline=pipeline.name)
    if trace.total_latency_ms == 0.0:
        trace.total_latency_ms = elapsed
    contexts = [c.document.text for c in trace.retrieved]
    return EvalAnswer(
        pipeline=pipeline.name,
        answer="".join(answer_parts).strip(),
        trace=trace,
        contexts=contexts,
    )


def run_question(pipes: dict, q: dict, model: str) -> EvalResult:
    answers: dict[str, EvalAnswer] = {}
    for key, pipe in pipes.items():
        answers[key] = run_one(pipe, q["question"], model)
    return EvalResult(
        question_id=q["id"],
        question=q["question"],
        expected_answer=q.get("expected_answer", ""),
        expected_sources=q.get("expected_sources", []),
        answers=answers,
    )
