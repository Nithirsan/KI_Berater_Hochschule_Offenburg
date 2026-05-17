"""Eval-Tab: Golden-Set durch alle 3 Pipelines + manuelle Bewertung + Export.

Aufruf in Streamlit über die linke Sidebar (Multipage). Die Page setzt
auf die in der Hauptapp gewählten Modell-/Embedding-Settings auf.
"""
from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import pandas as pd
import streamlit as st

from src.config import (
    DEFAULT_EMBEDDING_MODEL,
    DEFAULT_LLM_MODEL,
    EMBEDDING_MODELS,
    LLM_MODELS,
    PATHS,
    has_api_key,
)
from src.eval.ragas_eval import evaluate_dataset
from src.eval.runner import build_pipelines, load_golden_set, run_question
from src.pipelines.optimized_rag import OptimizedSettings
from src.ui.theme import inject_theme, render_header


st.set_page_config(
    page_title="RAG-Berater · Evaluation",
    page_icon="assets/logo.png",
    layout="wide",
)
inject_theme()
render_header("Evaluation · Golden-Set · RAGAs · manuelle Bewertung")

if not has_api_key():
    st.error("OPENAI_API_KEY fehlt – siehe README.")
    st.stop()


# ---------------------------------------------------------------- Konfig
with st.expander("Konfiguration", expanded=True):
    cols = st.columns(2)
    with cols[0]:
        model = st.selectbox(
            "LLM-Modell",
            options=[m["id"] for m in LLM_MODELS],
            index=[m["id"] for m in LLM_MODELS].index(
                st.session_state.get("llm_model", DEFAULT_LLM_MODEL)
            ),
            format_func=lambda mid: next(m["label"] for m in LLM_MODELS if m["id"] == mid),
        )
    with cols[1]:
        embedding = st.selectbox(
            "Embedding-Modell",
            options=[m["id"] for m in EMBEDDING_MODELS],
            index=[m["id"] for m in EMBEDDING_MODELS].index(
                st.session_state.get("emb_model", DEFAULT_EMBEDDING_MODEL)
            ),
            format_func=lambda eid: next(m["label"] for m in EMBEDDING_MODELS if m["id"] == eid),
        )

    questions = load_golden_set()
    n_total = len(questions)
    limit = st.slider(
        "Anzahl der Fragen verarbeiten",
        min_value=1,
        max_value=n_total,
        value=min(10, n_total),
        help="Bei großer Anzahl können API-Kosten anfallen (alle 3 Pipelines pro Frage).",
    )
    selected_qs = questions[:limit]

    st.caption(
        "Optimierte-RAG-Settings entsprechen dem Settings-Modal im Hauptchat. "
        "Hier mit Defaults (alle Optimierungen an)."
    )


# ---------------------------------------------------------------- Run
run_col, ragas_col = st.columns([1, 1])
with run_col:
    do_run = st.button("▶ Eval-Lauf starten", type="primary", use_container_width=True)
with ragas_col:
    do_ragas = st.checkbox("RAGAs-Metriken berechnen (langsamer + zusätzliche LLM-Calls)", value=False)


SESSION_KEY = "eval_results"


if do_run:
    rows: list[dict] = []
    samples_per_pipe: dict[str, list[dict]] = {"pure": [], "standard": [], "optimized": []}

    with st.spinner("Lade Pipelines + Indizes..."):
        pipes = build_pipelines(embedding_id=embedding, opt_settings=OptimizedSettings())

    progress = st.progress(0.0, text="Starte...")
    detail_area = st.container()
    for i, q in enumerate(selected_qs, start=1):
        progress.progress(i / len(selected_qs), text=f"Frage {i}/{len(selected_qs)}: {q['question']}")
        result = run_question(pipes, q, model=model)
        for key, ans in result.answers.items():
            t = ans.trace
            rows.append(
                {
                    "id": q["id"],
                    "question": q["question"],
                    "category": q.get("category", ""),
                    "facet_expected": q.get("facet", ""),
                    "pipeline": key,
                    "answer": ans.answer,
                    "expected_answer": q.get("expected_answer", ""),
                    "expected_sources": ", ".join(q.get("expected_sources", [])),
                    "retrieved": ", ".join(c.document.source for c in t.retrieved),
                    "facet_classified": t.facet or "",
                    "cot_steps": len(t.cot_steps),
                    "latency_ms": round(t.total_latency_ms, 1),
                    "tokens": t.llm_trace.total_tokens,
                    "cost_usd": round(t.llm_trace.total_cost_usd, 6),
                }
            )
            samples_per_pipe[key].append(
                {
                    "question": q["question"],
                    "answer": ans.answer,
                    "contexts": ans.contexts,
                    "ground_truth": q.get("expected_answer", ""),
                }
            )

    progress.empty()
    st.session_state[SESSION_KEY] = {
        "rows": rows,
        "samples": samples_per_pipe,
        "model": model,
        "embedding": embedding,
        "ragas": None,
    }
    if do_ragas:
        with st.spinner("Berechne RAGAs (LLM-as-a-judge)..."):
            ragas: dict[str, dict] = {}
            for key, samples in samples_per_pipe.items():
                ragas[key] = evaluate_dataset(samples, llm_model=model)
            st.session_state[SESSION_KEY]["ragas"] = ragas

# ---------------------------------------------------------------- Display

eval_state = st.session_state.get(SESSION_KEY)

if eval_state is None:
    st.info("Noch keine Eval gestartet.")
else:
    rows = eval_state["rows"]
    df = pd.DataFrame(rows)

    # ---------- Aggregat ---------------------------------------------------
    st.subheader("Aggregat-Metriken")
    agg = (
        df.groupby("pipeline")
        .agg(
            avg_latency_ms=("latency_ms", "mean"),
            avg_tokens=("tokens", "mean"),
            avg_cost_usd=("cost_usd", "mean"),
            total_cost_usd=("cost_usd", "sum"),
        )
        .round(3)
    )
    if eval_state.get("ragas"):
        for metric in ("faithfulness", "answer_relevancy", "context_precision", "context_recall"):
            agg[metric] = [
                round(eval_state["ragas"].get(p, {}).get(metric, float("nan")), 3)
                for p in agg.index
            ]
    st.dataframe(agg, use_container_width=True)

    # ---------- Manuelles Scoring + Detail-Ansicht -------------------------
    st.subheader("Detail & manuelle Bewertung (1-5 Sterne)")

    # Score-Speicher pro (question_id, pipeline)
    if "manual_scores" not in st.session_state:
        st.session_state["manual_scores"] = {}
    scores: dict = st.session_state["manual_scores"]

    for q in selected_qs:
        st.markdown(f"---\n**{q['id']} · {q['question']}**")
        st.caption(f"Erwartete Antwort: {q.get('expected_answer', '')}")

        cols = st.columns(3)
        for col, key in zip(cols, ("pure", "standard", "optimized")):
            row = next(
                (r for r in rows if r["id"] == q["id"] and r["pipeline"] == key), None
            )
            if not row:
                continue
            with col:
                title = {"pure": "① Pure LLM", "standard": "② Standard RAG", "optimized": "③ Optimiertes RAG"}[key]
                st.markdown(f"**{title}**")
                st.markdown(row["answer"] or "_(leer)_")
                st.caption(
                    f"⏱ {row['latency_ms']:.0f} ms · 🧮 {row['tokens']} Tokens · "
                    f"💰 ${row['cost_usd']:.5f}"
                    + (f" · CoT: {row['cot_steps']}" if row["cot_steps"] else "")
                )
                score_key = f"{q['id']}__{key}"
                cur = scores.get(score_key, 0)
                new = st.slider(
                    "Bewertung",
                    min_value=0,
                    max_value=5,
                    value=cur,
                    step=1,
                    key=f"slider_{score_key}",
                    label_visibility="collapsed",
                )
                scores[score_key] = new

    # ---------- Export -----------------------------------------------------
    st.subheader("Export")
    ts = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_bytes = df.to_csv(index=False).encode("utf-8")
    json_bytes = json.dumps(
        {
            "config": {
                "model": eval_state["model"],
                "embedding": eval_state["embedding"],
                "timestamp": ts,
            },
            "aggregate": agg.reset_index().to_dict(orient="records"),
            "ragas": eval_state.get("ragas"),
            "rows": rows,
            "manual_scores": scores,
        },
        ensure_ascii=False,
        indent=2,
    ).encode("utf-8")

    md_lines = [
        f"# Eval-Report {ts}",
        f"- Modell: `{eval_state['model']}`",
        f"- Embedding: `{eval_state['embedding']}`",
        "",
        "## Aggregat",
        agg.to_markdown(),
        "",
        "## Antworten",
    ]
    for q in selected_qs:
        md_lines.append(f"### {q['id']} · {q['question']}")
        md_lines.append(f"_Soll-Antwort_: {q.get('expected_answer', '')}\n")
        for key, label in [("pure", "Pure LLM"), ("standard", "Standard RAG"), ("optimized", "Optimiertes RAG")]:
            row = next(
                (r for r in rows if r["id"] == q["id"] and r["pipeline"] == key), None
            )
            if not row:
                continue
            score_lookup = f"{q['id']}__{key}"
            md_lines.append(f"**{label}** (Score {scores.get(score_lookup, 0)}/5)")
            md_lines.append(row["answer"])
            md_lines.append(
                f"_⏱ {row['latency_ms']:.0f} ms · {row['tokens']} Tokens · ${row['cost_usd']:.5f}_\n"
            )
    md_bytes = "\n".join(md_lines).encode("utf-8")

    cols = st.columns(3)
    cols[0].download_button(
        "⬇ CSV", data=csv_bytes, file_name=f"eval_{ts}.csv", mime="text/csv"
    )
    cols[1].download_button(
        "⬇ JSON", data=json_bytes, file_name=f"eval_{ts}.json", mime="application/json"
    )
    cols[2].download_button(
        "⬇ Markdown", data=md_bytes, file_name=f"eval_{ts}.md", mime="text/markdown"
    )

    # Auch nach results/ persistieren auf Wunsch
    if st.button("📁 Zusätzlich nach results/ speichern"):
        out_csv = PATHS.results / f"eval_{ts}.csv"
        out_json = PATHS.results / f"eval_{ts}.json"
        out_md = PATHS.results / f"eval_{ts}.md"
        out_csv.write_bytes(csv_bytes)
        out_json.write_bytes(json_bytes)
        out_md.write_bytes(md_bytes)
        st.success(f"Gespeichert in {PATHS.results}")
