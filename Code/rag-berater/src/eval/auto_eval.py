"""CLI-Auto-Eval: jagt das Golden-Set durch alle 3 Pipelines.

Aufruf::

    python -m src.eval.auto_eval [--model gpt-4o-mini] [--embedding openai:text-embedding-3-small]

Schreibt:
    results/eval_<timestamp>.csv     (Zeile pro Frage x Pipeline)
    results/eval_<timestamp>_summary.json (aggregierte Metriken)
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
from pathlib import Path

import pandas as pd
from tqdm import tqdm

from ..config import DEFAULT_EMBEDDING_MODEL, DEFAULT_LLM_MODEL, PATHS
from .ragas_eval import evaluate_dataset
from .runner import build_pipelines, load_golden_set, run_question


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_LLM_MODEL)
    ap.add_argument("--embedding", default=DEFAULT_EMBEDDING_MODEL)
    ap.add_argument(
        "--limit", type=int, default=0,
        help="Nur die ersten N Fragen verarbeiten (für Smoke-Tests).",
    )
    ap.add_argument("--skip-ragas", action="store_true", help="RAGAs überspringen (nur Effizienzmetriken).")
    args = ap.parse_args()

    questions = load_golden_set()
    if args.limit:
        questions = questions[: args.limit]

    print(f"[auto_eval] {len(questions)} Fragen, Modell={args.model}, Embedding={args.embedding}")
    pipes = build_pipelines(args.embedding)

    rows: list[dict] = []
    pipeline_samples: dict[str, list[dict]] = {k: [] for k in pipes}

    for q in tqdm(questions, desc="Fragen"):
        result = run_question(pipes, q, model=args.model)
        for key, ans in result.answers.items():
            t = ans.trace
            rows.append(
                {
                    "question_id": q["id"],
                    "question": q["question"],
                    "category": q.get("category", ""),
                    "difficulty": q.get("difficulty", ""),
                    "facet": q.get("facet", ""),
                    "pipeline": key,
                    "pipeline_name": ans.pipeline,
                    "answer": ans.answer,
                    "expected_answer": q.get("expected_answer", ""),
                    "expected_sources": "; ".join(q.get("expected_sources", [])),
                    "retrieved_sources": "; ".join(c.document.source for c in t.retrieved),
                    "facet_classified": t.facet or "",
                    "cot_steps": len(t.cot_steps),
                    "rerank_used": t.rerank_used,
                    "latency_ms": round(t.total_latency_ms, 1),
                    "input_tokens": t.llm_trace.total_input_tokens,
                    "output_tokens": t.llm_trace.total_output_tokens,
                    "total_tokens": t.llm_trace.total_tokens,
                    "cost_usd": round(t.llm_trace.total_cost_usd, 6),
                }
            )
            pipeline_samples[key].append(
                {
                    "question": q["question"],
                    "answer": ans.answer,
                    "contexts": ans.contexts,
                    "ground_truth": q.get("expected_answer", ""),
                }
            )

    ts = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    df = pd.DataFrame(rows)
    csv_path = PATHS.results / f"eval_{ts}.csv"
    df.to_csv(csv_path, index=False, encoding="utf-8")
    print(f"[auto_eval] CSV: {csv_path}")

    summary: dict = {
        "timestamp": ts,
        "model": args.model,
        "embedding": args.embedding,
        "n_questions": len(questions),
        "by_pipeline": {},
    }
    for key in pipes:
        sub = df[df["pipeline"] == key]
        summary["by_pipeline"][key] = {
            "avg_latency_ms": float(sub["latency_ms"].mean()),
            "avg_total_tokens": float(sub["total_tokens"].mean()),
            "avg_cost_usd": float(sub["cost_usd"].mean()),
            "total_cost_usd": float(sub["cost_usd"].sum()),
        }

    if not args.skip_ragas:
        print("[auto_eval] Berechne RAGAs-Metriken (kann dauern)...")
        for key, samples in pipeline_samples.items():
            print(f"  - {key}: {len(samples)} Samples")
            metrics = evaluate_dataset(samples, llm_model=args.model)
            summary["by_pipeline"][key]["ragas"] = metrics

    summary_path = PATHS.results / f"eval_{ts}_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"[auto_eval] Summary: {summary_path}")
    print(json.dumps(summary["by_pipeline"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
