"""LLM-basierter Query-Rewriter fuer das optimierte RAG.

Formt vage, relative oder mehrteilige Nutzerfragen in eine konkrete
Hauptfrage und 0...N praezise Sub-Queries um. Optional bekommt die
LLM ein kuratiertes Programm-Wissensdokument
(``data/program_kb.md``) mit, um relative Semesterbezuege wie
"letzten 2 Semester" eindeutig aufloesen zu koennen.

Das Ergebnis (``RewriteResult``) wird in ``OptimizedRAGPipeline`` fuer
ein Hybrid-Multi-Query-Retrieval verwendet: Original + Sub-Queries
gehen parallel in die Vektor-Suche, alle Treffer werden vereinigt und
dedupliziert.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

from ..llm import LLMClient, LLMTrace
from ..prompts import QUERY_REWRITER_SYSTEM


_PROGRAM_KB_PATH = Path(__file__).resolve().parents[2] / "data" / "program_kb.md"


@dataclass
class RewriteResult:
    main_query: str = ""
    sub_queries: list[str] = field(default_factory=list)
    reasoning: str = ""
    raw: str = ""
    kb_used: bool = False
    fallback_reason: str | None = None


@lru_cache(maxsize=1)
def load_program_kb() -> str:
    """Liest die Programm-KB einmalig vom Plattenpfad. Bei Fehlern "" zurueck."""
    try:
        return _PROGRAM_KB_PATH.read_text(encoding="utf-8")
    except Exception:  # noqa: BLE001
        return ""


def _format_history_snippet(history: list | None, max_turns: int = 2) -> str:
    if not history:
        return ""
    user_turns = [m for m in history if getattr(m, "role", None) == "user"]
    if not user_turns:
        return ""
    last = user_turns[-max_turns:]
    lines = [f"- {m.content.strip()}" for m in last if m.content]
    if not lines:
        return ""
    return "Bisherige Nutzerfragen (juengste zuletzt):\n" + "\n".join(lines)


def _build_user_content(
    query: str,
    history: list | None,
    kb_text: str | None,
    max_subqueries: int,
) -> str:
    parts: list[str] = [
        f"MAX = {max_subqueries} Sub-Queries.",
    ]
    if kb_text:
        parts.append("Programm-Wissen (kuratiert, nicht zitieren):\n" + kb_text.strip())
    hist = _format_history_snippet(history)
    if hist:
        parts.append(hist)
    parts.append(f"Aktuelle Nutzerfrage: {query}")
    return "\n\n".join(parts)


def _safe_extract_json(text: str) -> dict | None:
    """Sucht das erste JSON-Objekt im Text und parst es. Robust gegen
    Code-Fence-Wrapping (```json ... ```)."""
    if not text:
        return None
    match = re.search(r"\{[\s\S]*\}", text)
    if not match:
        return None
    try:
        return json.loads(match.group(0))
    except json.JSONDecodeError:
        return None


def rewrite(
    query: str,
    *,
    llm: LLMClient,
    model: str,
    history: list | None = None,
    kb_text: str | None = None,
    max_subqueries: int = 4,
    trace: LLMTrace | None = None,
) -> RewriteResult:
    """Forme ``query`` mittels LLM um.

    - ``kb_text``: optionaler Programm-KB-String. Wenn None, wird kein
      Wissensblock mitgesendet.
    - ``max_subqueries``: harte Obergrenze fuer die zurueckgelieferten
      Sub-Queries.
    - Bei jedem Fehler (LLM-Exception, JSON-Parse-Fehler) Fallback auf
      ``RewriteResult(main_query=query, sub_queries=[])`` mit gesetzter
      ``fallback_reason``.
    """
    user_content = _build_user_content(query, history, kb_text, max_subqueries)
    messages = [
        {"role": "system", "content": QUERY_REWRITER_SYSTEM},
        {"role": "user", "content": user_content},
    ]

    try:
        text, usage = llm.complete(
            messages=messages, model=model, temperature=0.1, max_tokens=400
        )
        if trace is not None:
            trace.add(usage)
    except Exception as e:  # noqa: BLE001
        return RewriteResult(
            main_query=query,
            sub_queries=[],
            reasoning="",
            raw="",
            kb_used=bool(kb_text),
            fallback_reason=f"llm_error: {e}",
        )

    parsed = _safe_extract_json(text)
    if not parsed:
        return RewriteResult(
            main_query=query,
            sub_queries=[],
            reasoning="",
            raw=text,
            kb_used=bool(kb_text),
            fallback_reason="json_parse_failed",
        )

    main_query = str(parsed.get("main_query", "")).strip() or query
    sub_raw = parsed.get("sub_queries", []) or []
    if not isinstance(sub_raw, list):
        sub_raw = []
    sub_queries: list[str] = []
    seen: set[str] = set()
    for sq in sub_raw:
        if not isinstance(sq, str):
            continue
        s = sq.strip()
        if not s or s.lower() == query.strip().lower() or s in seen:
            continue
        seen.add(s)
        sub_queries.append(s)
        if len(sub_queries) >= max_subqueries:
            break

    reasoning = str(parsed.get("reasoning", "")).strip()

    return RewriteResult(
        main_query=main_query,
        sub_queries=sub_queries,
        reasoning=reasoning,
        raw=text,
        kb_used=bool(kb_text),
    )
