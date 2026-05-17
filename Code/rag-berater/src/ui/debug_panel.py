"""Debug-Panel für eine Chat-Spalte.

Wird über das ``🔍 Debug``-Icon einer Spalte aufgeklappt und zeigt
genau die Infos, die für die jeweilige Pipeline sinnvoll sind:

- Pure LLM:        Latenz, Token-Verbrauch, geschätzte Kosten
- Standard RAG:    + retrievede Chunks (Datei, Vektor-Score)
- Optimiertes RAG: + Facette, CoT-Schritte, Re-Ranking-Scores, Settings-Snapshot
"""
from __future__ import annotations

import streamlit as st

from ..pipelines.base import PipelineTrace


def _format_pill(label: str, css_class: str = "") -> str:
    cls = f"status-pill {css_class}".strip()
    return f'<span class="{cls}">{label}</span>'


def render_debug(trace: PipelineTrace, key_prefix: str) -> None:
    """Rendert die Debug-Ansicht für einen Trace."""
    if trace is None:
        st.caption("Noch keine Anfrage gestellt.")
        return

    # ---------------- Performance / Tokens / Kosten ----------------
    cols = st.columns(4)
    cols[0].metric("Latenz total", f"{trace.total_latency_ms:.0f} ms")
    cols[1].metric("Tokens (in/out)", f"{trace.llm_trace.total_input_tokens} / {trace.llm_trace.total_output_tokens}")
    cols[2].metric("Tokens gesamt", trace.llm_trace.total_tokens)
    cols[3].metric("Kosten (USD)", f"${trace.llm_trace.total_cost_usd:.5f}")

    if trace.llm_trace.calls and trace.llm_trace.calls[0].first_token_ms:
        st.caption(f"Time-to-first-token: {trace.llm_trace.calls[0].first_token_ms:.0f} ms")

    # ---------------- Aktivierte Optimierungen (nur Optimized) ------
    pills: list[str] = []
    if trace.facet:
        pills.append(_format_pill(f"Facette: {trace.facet}", "facet"))
    if trace.query_aware_used:
        pills.append(_format_pill("Query-Aware", "facet"))
    if trace.rerank_used:
        pills.append(_format_pill("Re-Rank", "rerank"))
    if trace.cot_steps:
        pills.append(_format_pill(f"CoT: {len(trace.cot_steps)} Schritte", "cot"))
    if trace.rewrite_result is not None:
        rr = trace.rewrite_result
        n_sub = len(getattr(rr, "sub_queries", []) or [])
        pills.append(_format_pill(f"Rewrite: {n_sub} Sub-Queries", "facet"))
    if trace.hyde_text:
        pills.append(_format_pill("HyDE", "rerank"))
    if pills:
        st.markdown(" ".join(pills), unsafe_allow_html=True)

    # ---------------- Query-Rewriting -------------------------------
    if trace.rewrite_result is not None:
        rr = trace.rewrite_result
        with st.expander("Query-Rewriting", expanded=False):
            st.markdown(f"**Hauptfrage (umgeformt):** {rr.main_query}")
            sub_qs = getattr(rr, "sub_queries", []) or []
            if sub_qs:
                st.markdown("**Sub-Queries:**")
                for i, sq in enumerate(sub_qs, start=1):
                    st.markdown(f"{i}. {sq}")
            else:
                st.caption("Keine Sub-Queries (Rewriter sah Original als ausreichend).")
            if getattr(rr, "reasoning", ""):
                st.markdown(f"**Begruendung:** {rr.reasoning}")
            st.caption(
                f"Programm-Wissen genutzt: {'ja' if rr.kb_used else 'nein'}"
                + (
                    f" - Fallback: {rr.fallback_reason}"
                    if getattr(rr, "fallback_reason", None)
                    else ""
                )
            )
            if getattr(rr, "raw", ""):
                st.code(rr.raw, language="json")

    # ---------------- HyDE ------------------------------------------
    if trace.hyde_text:
        with st.expander("HyDE - Hypothetische Antwort", expanded=False):
            st.code(trace.hyde_text, language="markdown")
            st.caption(
                "Dieser Pseudo-Text wurde NICHT in die Endantwort uebernommen, "
                "sondern nur als zusaetzlicher Suchanker fuer die Vektor-Suche."
            )

    # ---------------- Multi-Query Trefferzaehler --------------------
    if trace.sub_query_hits:
        with st.expander(
            f"Multi-Query Treffer ({len(trace.sub_query_hits)} Suchanfragen)",
            expanded=False,
        ):
            for q, n in trace.sub_query_hits.items():
                st.markdown(f"- {q} -> **{n}** neue Chunks")

    # ---------------- Facet-Klassifikator ---------------------------
    if trace.facet_classifier_raw is not None:
        with st.expander("Facetten-Klassifikator (LLM-Output)", expanded=False):
            st.code(trace.facet_classifier_raw, language="json")

    # ---------------- CoT-Zwischenschritte --------------------------
    if trace.cot_steps:
        with st.expander(f"CoT-Schritte ({len(trace.cot_steps)})", expanded=False):
            for step in trace.cot_steps:
                st.markdown(f"**Schritt {step.step}** · Sub-Query: `{step.sub_query}`")
                if not step.new_chunks:
                    st.caption("Keine neuen Treffer.")
                else:
                    for c in step.new_chunks:
                        st.caption(
                            f"+ {c.document.source} (Score {c.score:.3f})"
                        )

    # ---------------- Retrieved Chunks ------------------------------
    if trace.retrieved:
        with st.expander(f"Retrievede Quellen ({len(trace.retrieved)})", expanded=False):
            for i, c in enumerate(trace.retrieved, start=1):
                meta = c.document.metadata or {}
                ident_parts: list[str] = []
                if meta.get("modul_id"):
                    ident_parts.append(str(meta["modul_id"]))
                if meta.get("modul_name"):
                    ident_parts.append(str(meta["modul_name"]))
                if meta.get("semester"):
                    ident_parts.append(f"Sem {meta['semester']}")
                ident = " · ".join(ident_parts) or c.document.source

                score_bits = [f"vec {c.score:.3f}"]
                if c.rerank_score is not None:
                    score_bits.append(f"rr {c.rerank_score:.3f}")
                st.markdown(
                    f"**{i}. {ident}**  "
                    f"<span style='color:#888;font-size:12px;'>"
                    f"({' · '.join(score_bits)}) · {c.document.source}</span>",
                    unsafe_allow_html=True,
                )
                preview = c.document.text.strip()
                if len(preview) > 600:
                    preview = preview[:600] + "..."
                st.code(preview, language="markdown")

    # ---------------- Settings-Snapshot -----------------------------
    if trace.settings_snapshot:
        with st.expander("Aktive Einstellungen", expanded=False):
            st.json(trace.settings_snapshot)
