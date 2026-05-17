"""Streaming-OpenAI-Client mit Token-Zählung und Latenz-Messung.

Wird von allen drei Pipelines geteilt. Die Kosten/Tokenwerte fließen in
den Debug-Panel-Output ein, damit der Vergleich der drei RAG-Varianten
auch eine Effizienz-Dimension hat (vgl. Gliederung Kap. V).
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Iterator

import tiktoken
from openai import OpenAI

from .config import OPENAI_API_KEY


# Grobe Preise pro 1M Tokens (Stand 2026, Anzeige-only).
_PRICE_PER_1M = {
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4.1-mini": (0.40, 1.60),
    "gpt-4o": (2.50, 10.00),
    "gpt-4.1": (2.00, 8.00),
}


@dataclass
class LLMUsage:
    """Sammelt Metriken über einen einzelnen LLM-Aufruf."""

    model: str = ""
    input_tokens: int = 0
    output_tokens: int = 0
    latency_ms: float = 0.0
    first_token_ms: float | None = None  # Time-to-first-token

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens

    @property
    def estimated_cost_usd(self) -> float:
        prices = _PRICE_PER_1M.get(self.model)
        if not prices:
            return 0.0
        in_p, out_p = prices
        return (self.input_tokens * in_p + self.output_tokens * out_p) / 1_000_000


@dataclass
class LLMTrace:
    """Sammelt mehrere LLMUsages (z.B. Klassifikator + Generation + CoT-Schritte)."""

    calls: list[LLMUsage] = field(default_factory=list)

    def add(self, usage: LLMUsage) -> None:
        self.calls.append(usage)

    @property
    def total_input_tokens(self) -> int:
        return sum(u.input_tokens for u in self.calls)

    @property
    def total_output_tokens(self) -> int:
        return sum(u.output_tokens for u in self.calls)

    @property
    def total_tokens(self) -> int:
        return self.total_input_tokens + self.total_output_tokens

    @property
    def total_cost_usd(self) -> float:
        return sum(u.estimated_cost_usd for u in self.calls)


def _get_encoder(model: str):
    try:
        return tiktoken.encoding_for_model(model)
    except KeyError:
        return tiktoken.get_encoding("cl100k_base")


def count_tokens(text: str, model: str = "gpt-4o-mini") -> int:
    if not text:
        return 0
    enc = _get_encoder(model)
    return len(enc.encode(text))


def messages_token_count(messages: list[dict], model: str) -> int:
    """Approximation für Chat-Messages (entspricht ~4 Tokens Overhead pro Nachricht)."""
    total = 0
    for m in messages:
        total += 4
        total += count_tokens(m.get("content", ""), model)
    return total + 2


class LLMClient:
    """Dünner Wrapper um den OpenAI-Client mit Streaming + Usage-Erfassung."""

    def __init__(self, api_key: str | None = None):
        key = api_key or OPENAI_API_KEY
        if not key:
            raise RuntimeError(
                "OPENAI_API_KEY nicht gesetzt. Bitte .env anlegen (siehe .env.example)."
            )
        self.client = OpenAI(api_key=key)

    # ------------------------------------------------------------------ stream
    def stream(
        self,
        messages: list[dict],
        model: str,
        temperature: float = 0.2,
        max_tokens: int = 1024,
    ) -> Iterator[tuple[str, LLMUsage]]:
        """Streamt die Antwort Token-für-Token.

        Yields:
            (chunk_text, usage_so_far). Der letzte yield enthält die finale
            Usage inkl. genauer Werte aus dem ``usage``-Feld der API.
        """
        usage = LLMUsage(model=model)
        usage.input_tokens = messages_token_count(messages, model)

        t0 = time.perf_counter()
        stream = self.client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
            stream=True,
            stream_options={"include_usage": True},
        )

        first_token_seen = False
        collected = []
        for event in stream:
            # API-Usage am Stream-Ende
            if getattr(event, "usage", None):
                usage.input_tokens = event.usage.prompt_tokens
                usage.output_tokens = event.usage.completion_tokens

            choices = getattr(event, "choices", None)
            if not choices:
                continue
            delta = choices[0].delta
            content = getattr(delta, "content", None)
            if content:
                if not first_token_seen:
                    usage.first_token_ms = (time.perf_counter() - t0) * 1000.0
                    first_token_seen = True
                collected.append(content)
                yield content, usage

        usage.latency_ms = (time.perf_counter() - t0) * 1000.0
        if usage.output_tokens == 0:
            usage.output_tokens = count_tokens("".join(collected), model)
        # Finaler Yield mit kompletter Usage (leerer chunk).
        yield "", usage

    # ------------------------------------------------------------------ complete
    def complete(
        self,
        messages: list[dict],
        model: str,
        temperature: float = 0.0,
        max_tokens: int = 512,
    ) -> tuple[str, LLMUsage]:
        """Nicht-Streaming-Variante (für Klassifikator, CoT-Schritte etc.)."""
        usage = LLMUsage(model=model)
        usage.input_tokens = messages_token_count(messages, model)

        t0 = time.perf_counter()
        resp = self.client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        usage.latency_ms = (time.perf_counter() - t0) * 1000.0
        if resp.usage:
            usage.input_tokens = resp.usage.prompt_tokens
            usage.output_tokens = resp.usage.completion_tokens

        text = resp.choices[0].message.content or ""
        if usage.output_tokens == 0:
            usage.output_tokens = count_tokens(text, model)
        return text, usage
