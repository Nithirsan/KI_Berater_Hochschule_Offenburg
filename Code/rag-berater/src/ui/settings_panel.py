"""Settings-Panels fuer die beiden RAG-Spalten.

- ``render_standard_settings()``  -> Spalte 2 (Standard RAG)
- ``render_settings()``           -> Spalte 3 (Optimiertes RAG)

Beide Panels rendern ZUERST den gemeinsamen ``Shared``-Block (Top-K,
Quellen-Zitat-Pflicht, Score-Schwelle) und schreiben in denselben
``st.session_state["shared_rag_settings"]``-Eintrag - damit sind die
Werte automatisch synchron.

Nur das Optimized-Panel zeigt zusaetzlich die Optimierungs-Toggles
(Multi-Facet, Re-Ranking, CoT, ...).
"""
from __future__ import annotations

import streamlit as st

from ..pipelines.optimized_rag import OptimizedSettings
from ..pipelines.shared_settings import SharedRAGSettings


_OPT_KEY = "opt_settings"
_SHARED_KEY = "shared_rag_settings"


# --------------------------------------------------------------- accessors


def get_settings() -> OptimizedSettings:
    if _OPT_KEY not in st.session_state:
        st.session_state[_OPT_KEY] = OptimizedSettings()
    return st.session_state[_OPT_KEY]


def get_shared() -> SharedRAGSettings:
    if _SHARED_KEY not in st.session_state:
        st.session_state[_SHARED_KEY] = SharedRAGSettings()
    return st.session_state[_SHARED_KEY]


# --------------------------------------------------------------- shared block


def render_shared_block(key_prefix: str) -> SharedRAGSettings:
    """Rendert die gemeinsamen RAG-Widgets (ohne Datensatz-Umschalter).

    ``key_prefix`` (z.B. ``"std"`` oder ``"opt"``) macht die Streamlit-
    Widget-Keys eindeutig zwischen den beiden Aufrufpunkten - sonst
    beschwert sich Streamlit ueber Duplicate-Keys.
    """
    s = get_shared()

    st.markdown("**Gemeinsame RAG-Einstellungen** (gelten fuer Standard *und* Optimiert)")
    st.caption(
        "**Korpus (fest):** Spalte 2 = grobe Semester-Chunks · Spalte 3 = fein/facettiertes Modulhandbuch."
    )

    new_top_k = st.slider(
        "Top-K (Chunks an das LLM)",
        min_value=1,
        max_value=15,
        value=s.top_k,
        step=1,
        key=f"{key_prefix}_shared_top_k",
        help="Anzahl der Chunks, die nach allen Optimierungen tatsaechlich "
        "in den Prompt aufgenommen werden.",
    )

    new_force_citations = st.toggle(
        "Quellen-Zitat-Pflicht",
        value=s.force_citations,
        key=f"{key_prefix}_shared_force_citations",
        help="Wenn an, wird im System-Prompt eine explizite Pflicht zur "
        "Quellenangabe in eckigen Klammern ergaenzt.",
    )

    new_score_threshold = st.slider(
        "Score-Schwelle",
        min_value=0.0,
        max_value=0.8,
        value=float(s.score_threshold),
        step=0.05,
        key=f"{key_prefix}_shared_score_threshold",
        help="Chunks mit Cosine-Score unter diesem Wert werden vor der "
        "Generation verworfen. 0.0 = kein Cutoff.",
    )

    s.top_k = int(new_top_k)
    s.force_citations = bool(new_force_citations)
    s.score_threshold = float(new_score_threshold)
    return s


def render_optimized_pipeline_settings(o: OptimizedSettings, key_prefix: str) -> None:
    """Nur Optimiert-Pipeline-Toggles/Slider (ohne gemeinsamen Shared-Block).

    Nutzt ein eigenes ``key_prefix`` fuer Widget-Keys (z. B. Dialog „Neue Variante“).
    Schreibt Rueckgabewerte in ``o`` (in-place).
    """
    st.markdown("**Optimiert-RAG: Hebel & Retrieval-Parameter**")
    st.caption(
        "Entspricht den Optimierungen aus der Bachelorarbeit. "
        "Alles aus = Verhalten naeher an Standard-RAG (feiner Chunking-Store)."
    )

    if st.button(
        "Paper-Preset laden (Lit. [3][5][6] + Re-Rank, ohne Query-Rewrite/HyDE)",
        key=f"{key_prefix}_paper_preset",
        help="Entspricht der engen Literatur-Story der Hausarbeit.",
    ):
        paper = OptimizedSettings.for_paper()
        for fn in OptimizedSettings.__dataclass_fields__:
            setattr(o, fn, getattr(paper, fn))
        pfx = f"{key_prefix}_"
        for k in list(st.session_state.keys()):
            if isinstance(k, str) and k.startswith(pfx) and "variant_name" not in k and "variant_desc" not in k:
                st.session_state.pop(k, None)
        st.rerun()

    o.multi_facet = st.toggle(
        "Multi-Facet-Retrieval [3]",
        value=o.multi_facet,
        key=f"{key_prefix}_multi_facet",
        help="Klassifiziert die Anfrage und filtert den Vektor-Index auf die "
        "relevanten Facetten (modul / allgemein / metadaten).",
    )
    o.query_aware = st.toggle(
        "Query-Aware Re-Weighting [4]",
        value=o.query_aware,
        key=f"{key_prefix}_query_aware",
        help="Boost-Score fuer Treffer, deren Modul-ID/Semester zur Anfrage passen.",
    )
    o.rerank = st.toggle(
        "Cross-Encoder Re-Ranking",
        value=o.rerank,
        key=f"{key_prefix}_rerank",
        help="BGE-Reranker-v2-m3 ordnet die Top-k Treffer neu (langsamer, aber praeziser).",
    )
    o.cot = st.toggle(
        "Iteratives CoT-Retrieval [5]",
        value=o.cot,
        key=f"{key_prefix}_cot",
        help="Mehrstufige Retrieval-Schleife mit Reasoning-getriebenen Folge-Suchen.",
    )
    o.structured_prompt = st.toggle(
        "Strukturiertes Prompting [6]",
        value=o.structured_prompt,
        key=f"{key_prefix}_structured_prompt",
        help="Prompt-Programming mit Rolle, Schritten und Antwort-Schema "
        "(Kernaussage / Details / Quellen).",
    )

    st.markdown("---")
    st.markdown("**Query-Transformation** (vor dem Retrieval)")

    o.query_rewrite = st.toggle(
        "Query-Rewriting (LLM)",
        value=o.query_rewrite,
        key=f"{key_prefix}_query_rewrite",
        help="Eine LLM formt vage/relative Anfragen in konkrete Sub-Queries um.",
    )
    o.query_rewrite_use_kb = st.toggle(
        "Programm-Wissen mitgeben",
        value=o.query_rewrite_use_kb,
        disabled=not o.query_rewrite,
        key=f"{key_prefix}_query_rewrite_use_kb",
        help="Gibt dem Rewriter ein kuratiertes Strukturwissen zum Studiengang mit.",
    )
    o.query_rewrite_max_subqueries = st.slider(
        "Max. Sub-Queries",
        min_value=1,
        max_value=6,
        value=o.query_rewrite_max_subqueries,
        step=1,
        disabled=not o.query_rewrite,
        key=f"{key_prefix}_query_rewrite_max_subqueries",
    )
    o.hyde = st.toggle(
        "HyDE-Embedding",
        value=o.hyde,
        key=f"{key_prefix}_hyde",
        help="Hypothetical Document Embeddings: zusaetzlicher Such-Anker per LLM.",
    )

    st.markdown("---")

    o.top_k_initial = st.slider(
        "Top-k Vektor-Suche (initialer Pool)",
        min_value=5,
        max_value=40,
        value=o.top_k_initial,
        step=5,
        key=f"{key_prefix}_top_k_initial",
    )
    o.top_n_final = st.slider(
        "Top-n nach Re-Ranking (interner Pool)",
        min_value=3,
        max_value=12,
        value=o.top_n_final,
        step=1,
        key=f"{key_prefix}_top_n_final",
        help="Wird vom Shared-Top-K als endgueltige Obergrenze ueberschrieben, "
        "falls Shared-Top-K kleiner ist.",
    )
    o.cot_max_steps = st.slider(
        "CoT max. Schritte",
        min_value=1,
        max_value=5,
        value=o.cot_max_steps,
        step=1,
        disabled=not o.cot,
        key=f"{key_prefix}_cot_max_steps",
    )


def render_standard_settings() -> SharedRAGSettings:
    st.caption(
        "Diese Einstellungen wirken auf den Standard-RAG-Chat *und* den "
        "Optimierten RAG-Chat gleichzeitig - so bleibt der wissenschaftliche "
        "Vergleich fair."
    )
    return render_shared_block("std")


# --------------------------------------------------------------- optimized panel


def render_settings() -> OptimizedSettings:
    s = get_settings()

    # 1) Shared-Block oben (synchron mit dem Standard-Panel).
    render_shared_block("opt")

    st.markdown("---")
    if st.button(
        "Paper-Preset laden (Lit. [3][5][6] + Re-Rank, ohne Query-Rewrite/HyDE)",
        key="opt_paper_preset",
        help="Entspricht der engen Literatur-Story der Hausarbeit.",
    ):
        st.session_state[_OPT_KEY] = OptimizedSettings.for_paper()
        st.rerun()

    st.markdown("**Optimierungen** (nur fuer das Optimierte RAG)")

    st.caption(
        "Jeder Toggle entspricht einer Optimierung aus der Bachelorarbeit. "
        "Ist alles deaktiviert, verhaelt sich die Pipeline aehnlich zur Baseline."
    )

    s.multi_facet = st.toggle(
        "Multi-Facet-Retrieval [3]",
        value=s.multi_facet,
        help="Klassifiziert die Anfrage und filtert den Vektor-Index auf die "
        "relevanten Facetten (modul / allgemein / metadaten).",
    )
    s.query_aware = st.toggle(
        "Query-Aware Re-Weighting [4]",
        value=s.query_aware,
        help="Boost-Score fuer Treffer, deren Modul-ID/Semester zur Anfrage passen.",
    )
    s.rerank = st.toggle(
        "Cross-Encoder Re-Ranking",
        value=s.rerank,
        help="BGE-Reranker-v2-m3 ordnet die Top-k Treffer neu (langsamer, aber praeziser).",
    )
    s.cot = st.toggle(
        "Iteratives CoT-Retrieval [5]",
        value=s.cot,
        help="Mehrstufige Retrieval-Schleife mit Reasoning-getriebenen Folge-Suchen.",
    )
    s.structured_prompt = st.toggle(
        "Strukturiertes Prompting [6]",
        value=s.structured_prompt,
        help="Prompt-Programming mit Rolle, Schritten und Antwort-Schema "
        "(Kernaussage / Details / Quellen).",
    )

    st.markdown("---")
    st.markdown("**Query-Transformation** (vor dem Retrieval)")

    s.query_rewrite = st.toggle(
        "Query-Rewriting (LLM)",
        value=s.query_rewrite,
        help="Eine LLM formt vage/relative Anfragen ('letzten 2 Semestern') in "
        "konkrete Sub-Queries um. Hybrid Multi-Query: Original + Sub-Queries "
        "gehen parallel in die Vektor-Suche, alle Treffer werden vereinigt.",
    )
    s.query_rewrite_use_kb = st.toggle(
        "Programm-Wissen mitgeben",
        value=s.query_rewrite_use_kb,
        disabled=not s.query_rewrite,
        help="Gibt dem Rewriter ein kuratiertes Strukturwissen zum Studiengang "
        "(7 Semester, Praxissemester, Modul-Index) mit, damit relative "
        "Semesterbezuege eindeutig aufgeloest werden.",
    )
    s.query_rewrite_max_subqueries = st.slider(
        "Max. Sub-Queries",
        min_value=1,
        max_value=6,
        value=s.query_rewrite_max_subqueries,
        step=1,
        disabled=not s.query_rewrite,
    )
    s.hyde = st.toggle(
        "HyDE-Embedding",
        value=s.hyde,
        help="Hypothetical Document Embeddings: eine LLM erzeugt eine plausible "
        "Pseudo-Antwort, die als zusaetzlicher Such-Anker embedded wird. "
        "Hilft bei kurzen, vagen Fragen, kostet aber einen extra LLM-Call.",
    )

    st.markdown("---")

    s.top_k_initial = st.slider(
        "Top-k Vektor-Suche (initialer Pool)",
        min_value=5,
        max_value=40,
        value=s.top_k_initial,
        step=5,
    )
    s.top_n_final = st.slider(
        "Top-n nach Re-Ranking (interner Pool)",
        min_value=3,
        max_value=12,
        value=s.top_n_final,
        step=1,
        help="Wird vom Shared-Top-K als endgueltige Obergrenze ueberschrieben, "
        "falls Shared-Top-K kleiner ist.",
    )
    s.cot_max_steps = st.slider(
        "CoT max. Schritte",
        min_value=1,
        max_value=5,
        value=s.cot_max_steps,
        step=1,
        disabled=not s.cot,
    )

    return s
