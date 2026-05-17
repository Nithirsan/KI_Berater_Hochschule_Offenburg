"""Gemeinsame Datentypen und abstrakte Basisklasse für alle Pipelines."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterator, Protocol

from ..llm import LLMTrace, LLMUsage
from ..vectorstore import RetrievedChunk


@dataclass
class ChatMessage:
    role: str  # "user" | "assistant"
    content: str


@dataclass
class StreamEvent:
    """Ein Event aus dem Pipeline-Stream.

    - ``delta``: neuer Text-Chunk für die UI (kann leer sein, wenn nur Status-Info).
    - ``status``: kurzer Statustext (z.B. "Klassifiziere Anfrage...").
    - ``done``: True am Ende des Streams; ``trace`` ist dann gefüllt.
    """

    delta: str = ""
    status: str | None = None
    done: bool = False
    trace: "PipelineTrace | None" = None


@dataclass
class CoTStep:
    step: int
    sub_query: str
    new_chunks: list[RetrievedChunk] = field(default_factory=list)


@dataclass
class PipelineTrace:
    """Sammelt alle Debug-Infos eines Durchlaufs für das Debug-Panel."""

    pipeline: str = ""
    final_answer: str = ""
    retrieved: list[RetrievedChunk] = field(default_factory=list)
    facet: str | None = None
    facet_classifier_raw: str | None = None
    cot_steps: list[CoTStep] = field(default_factory=list)
    rerank_used: bool = False
    query_aware_used: bool = False
    rewrite_result: object = None  # RewriteResult; spaet importiert um Zyklen zu vermeiden
    hyde_text: str | None = None
    sub_query_hits: dict[str, int] = field(default_factory=dict)
    settings_snapshot: dict = field(default_factory=dict)
    llm_trace: LLMTrace = field(default_factory=LLMTrace)
    total_latency_ms: float = 0.0


class Pipeline(Protocol):
    name: str

    def stream(
        self,
        question: str,
        history: list[ChatMessage],
        model: str,
    ) -> Iterator[StreamEvent]: ...
