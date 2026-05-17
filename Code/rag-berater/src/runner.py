"""Hilfen, um die drei Pipelines parallel laufen zu lassen.

Streamlit ist single-threaded für Reruns, aber wir können während eines
einzigen Reruns mehrere Hintergrund-Threads starten und ihre Stream-Events
in das jeweils zugewiesene ``st.empty()``-Placeholder zurückschreiben.
"""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from queue import Empty, Queue
from typing import Any, Callable, Iterable

from .pipelines.base import ChatMessage, PipelineTrace, StreamEvent


@dataclass
class PipelineRun:
    """Ein einzelner Pipeline-Lauf, der parallel zu anderen ausgeführt wird."""

    column_id: str
    pipeline: Any  # Pipeline-Protocol
    question: str
    history: list[ChatMessage]
    model: str
    answer_placeholder: Any
    status_placeholder: Any


@dataclass
class RunResult:
    answer: str
    trace: PipelineTrace | None
    error: str | None = None


def _worker(run: PipelineRun, q: Queue) -> None:
    try:
        for evt in run.pipeline.stream(run.question, run.history, run.model):
            q.put(evt)
    except Exception as e:  # noqa: BLE001
        q.put(StreamEvent(delta=f"\n\n[Fehler in {run.pipeline.name}: {e}]", done=True))
    finally:
        q.put(None)  # sentinel


def run_parallel(
    runs: Iterable[PipelineRun],
    on_progress: Callable[[], None] | None = None,
) -> dict[str, RunResult]:
    """Startet alle Runs parallel und aktualisiert die Placeholder live."""
    runs = list(runs)
    queues: dict[str, Queue] = {r.column_id: Queue() for r in runs}
    threads: list[threading.Thread] = []
    for r in runs:
        t = threading.Thread(target=_worker, args=(r, queues[r.column_id]), daemon=True)
        t.start()
        threads.append(t)

    accumulated: dict[str, list[str]] = {r.column_id: [] for r in runs}
    traces: dict[str, PipelineTrace | None] = {r.column_id: None for r in runs}
    finished: dict[str, bool] = {r.column_id: False for r in runs}
    runs_by_id: dict[str, PipelineRun] = {r.column_id: r for r in runs}

    while not all(finished.values()):
        progressed = False
        for cid, q in queues.items():
            if finished[cid]:
                continue
            try:
                evt = q.get(timeout=0.05)
            except Empty:
                continue
            progressed = True
            if evt is None:
                finished[cid] = True
                continue
            run = runs_by_id[cid]
            if evt.status:
                run.status_placeholder.caption(f"⏳ {evt.status}")
            if evt.delta:
                accumulated[cid].append(evt.delta)
                run.answer_placeholder.markdown("".join(accumulated[cid]))
            if evt.done:
                traces[cid] = evt.trace
        if on_progress is not None:
            on_progress()
        if not progressed:
            time.sleep(0.02)

    for r in runs:
        r.status_placeholder.empty()
        r.answer_placeholder.markdown("".join(accumulated[r.column_id]))

    return {
        cid: RunResult(
            answer="".join(accumulated[cid]),
            trace=traces[cid],
        )
        for cid in queues
    }
