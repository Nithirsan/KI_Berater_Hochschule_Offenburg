"""Chat-Pipeline ohne RAG.

Das Modell antwortet ausschließlich aus dem parametrischen Wissen.
Multi-Turn-History wird mitgegeben, damit Folgefragen funktionieren.
"""
from __future__ import annotations

import time
from typing import Iterator

from ..llm import LLMClient
from ..prompts import PURE_LLM_SYSTEM
from .base import ChatMessage, PipelineTrace, StreamEvent


class PureLLMPipeline:
    name = "Pure LLM"

    def __init__(self, llm: LLMClient):
        self.llm = llm

    def stream(
        self,
        question: str,
        history: list[ChatMessage],
        model: str,
    ) -> Iterator[StreamEvent]:
        trace = PipelineTrace(pipeline=self.name)
        t0 = time.perf_counter()

        messages: list[dict] = [{"role": "system", "content": PURE_LLM_SYSTEM}]
        for m in history:
            messages.append({"role": m.role, "content": m.content})
        messages.append({"role": "user", "content": question})

        full = []
        for delta, usage in self.llm.stream(messages=messages, model=model, temperature=0.3):
            if delta:
                full.append(delta)
                yield StreamEvent(delta=delta)
            else:
                trace.llm_trace.add(usage)

        trace.final_answer = "".join(full)
        trace.total_latency_ms = (time.perf_counter() - t0) * 1000.0
        yield StreamEvent(done=True, trace=trace)
