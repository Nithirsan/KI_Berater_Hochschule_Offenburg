"""RAGAs-basierte Qualitätsmetriken.

Berechnet Faithfulness, Answer Relevancy, Context Precision und
Context Recall (LLM-as-a-judge). Greift dabei auf das in der App
ausgewählte LLM zurück.

Wird **lazy** importiert, weil RAGAs eine ganze Reihe schwerer
Abhängigkeiten zieht (datasets, langchain) und beim App-Start
nicht benötigt wird.
"""
from __future__ import annotations

from typing import Any


METRIC_NAMES = ("faithfulness", "answer_relevancy", "context_precision", "context_recall")


def evaluate_dataset(samples: list[dict], llm_model: str = "gpt-4o-mini") -> dict[str, float]:
    """Erwartet Samples mit den Feldern:

        - ``question`` (str)
        - ``answer`` (str)
        - ``contexts`` (list[str])
        - ``ground_truth`` (str)

    Liefert ein Dict mit den durchschnittlichen Metrik-Werten.
    Bei einer Exception (z.B. fehlende Internet/RAGAs-Probleme) werden
    NaN-Platzhalter zurückgegeben, damit das Eval-Skript nicht abbricht.
    """
    try:
        from datasets import Dataset
        from ragas import evaluate
        from ragas.llms import LangchainLLMWrapper
        from ragas.metrics import (
            answer_relevancy,
            context_precision,
            context_recall,
            faithfulness,
        )
        from langchain_openai import ChatOpenAI

        llm = LangchainLLMWrapper(ChatOpenAI(model=llm_model, temperature=0.0))

        ds = Dataset.from_list(
            [
                {
                    "user_input": s["question"],
                    "response": s["answer"],
                    "retrieved_contexts": s.get("contexts") or [""],
                    "reference": s["ground_truth"],
                }
                for s in samples
            ]
        )
        metrics: list[Any] = [faithfulness, answer_relevancy, context_precision, context_recall]
        result = evaluate(ds, metrics=metrics, llm=llm)
        df = result.to_pandas()
        out: dict[str, float] = {}
        for name in METRIC_NAMES:
            if name in df.columns:
                out[name] = float(df[name].dropna().mean()) if not df[name].dropna().empty else float("nan")
            else:
                out[name] = float("nan")
        return out
    except Exception as e:  # noqa: BLE001
        return {n: float("nan") for n in METRIC_NAMES} | {"_error": str(e)}
