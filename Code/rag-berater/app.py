"""Streamlit-Hauptapp: 3-Spalten-Vergleich der RAG-Pipelines.

Layout:
    [Header: HSO-Logo + Titel + Modell-/Embedding-Auswahl]
    [Spalte 1: Pure LLM] [Spalte 2: Standard RAG] [Spalte 3: Optimiertes RAG]
    [globale Eingabe (Broadcast an alle 3)]

Die drei Pipelines streamen parallel; Debug-/Settings-Panels sind pro Spalte
über Buttons im Spalten-Header zugänglich.
"""
from __future__ import annotations

import streamlit as st

from src.config import (
    DEFAULT_EMBEDDING_MODEL,
    DEFAULT_LLM_MODEL,
    EMBEDDING_MODELS,
    LLM_MODELS,
    has_api_key,
)
from src.embeddings import get_embedder
from src.ingest import load_optimized_docs, load_standard_docs
from src.llm import LLMClient
from src.pipelines.optimized_rag import OptimizedRAGPipeline
from src.pipelines.pure_llm import PureLLMPipeline
from src.pipelines.standard_rag import StandardRAGPipeline
from src.runner import PipelineRun, run_parallel
from src.ui import chat_panel, debug_panel, settings_panel
from src.ui.theme import inject_theme, render_header
from src.vectorstore import VectorStore
from src.config import index_dir


st.set_page_config(
    page_title="RAG-Berater HSO",
    page_icon="assets/logo.png",
    layout="wide",
    initial_sidebar_state="collapsed",
)

inject_theme()


# ----------------------------------------------------------------- Cached resources


@st.cache_resource(show_spinner=False)
def _llm_client() -> LLMClient:
    return LLMClient()


@st.cache_resource(show_spinner="Lade Embedding-Modell...")
def _store(dataset: str, embedding_id: str) -> VectorStore:
    """Baut/lädt den FAISS-Index für (Dataset, Embedding-Modell)."""
    embedder = get_embedder(embedding_id)
    folder = index_dir(dataset, embedding_id)
    factory = load_standard_docs if dataset == "standard" else load_optimized_docs
    return VectorStore.load_or_build(folder, embedder, factory)


@st.cache_resource(show_spinner="Lade Cross-Encoder (BGE-Reranker-v2-m3)...")
def _warmup_reranker() -> bool:
    """Laedt das Re-Ranker-Modell beim App-Start in den RAM, damit die
    erste Anfrage nicht spuerbar langsamer ist als alle folgenden.

    Wird nur aufgerufen, wenn der Reranker-Toggle (Default: an) gesetzt ist.
    """
    from src.retrieval.reranker import warmup

    warmup()
    return True


# ----------------------------------------------------------------- API-Key check


if not has_api_key():
    inject_theme()
    render_header("Bitte zuerst OPENAI_API_KEY in .env eintragen")
    st.error(
        "Es ist kein gültiger OPENAI_API_KEY hinterlegt. "
        "Lege eine `.env` an (siehe `.env.example`) und starte die App neu."
    )
    st.stop()


# ----------------------------------------------------------------- Header / Selectors


render_header("Pure LLM · Standard RAG · Optimiertes RAG · Bachelorarbeit Navarathinam 2026")

with st.container():
    sel_cols = st.columns([2, 2, 1, 1])
    with sel_cols[0]:
        model_idx = next(
            (i for i, m in enumerate(LLM_MODELS) if m["id"] == st.session_state.get("llm_model", DEFAULT_LLM_MODEL)),
            0,
        )
        chosen_model = st.selectbox(
            "LLM-Modell (für alle 3 Chats)",
            options=[m["id"] for m in LLM_MODELS],
            format_func=lambda mid: next(m["label"] for m in LLM_MODELS if m["id"] == mid),
            index=model_idx,
            key="llm_model",
        )
    with sel_cols[1]:
        emb_idx = next(
            (i for i, m in enumerate(EMBEDDING_MODELS) if m["id"] == st.session_state.get("emb_model", DEFAULT_EMBEDDING_MODEL)),
            0,
        )
        chosen_emb = st.selectbox(
            "Embedding-Modell (für RAG-Indizes)",
            options=[m["id"] for m in EMBEDDING_MODELS],
            format_func=lambda eid: next(m["label"] for m in EMBEDDING_MODELS if m["id"] == eid),
            index=emb_idx,
            key="emb_model",
            help="Beim Wechsel wird der Index für das neue Modell beim ersten Lauf gebaut.",
        )
    with sel_cols[2]:
        if st.button("🔁 Indizes neu bauen", use_container_width=True):
            _store.clear()
            st.toast("Index-Cache geleert. Indizes werden beim nächsten Lauf neu gebaut.")
    with sel_cols[3]:
        if st.button("🧹 Alle Chats reset", type="primary", use_container_width=True):
            for k in ("col_pure", "col_standard", "col_optimized"):
                if k in st.session_state:
                    st.session_state[k].reset()
            st.rerun()


# ----------------------------------------------------------------- VectorStores


with st.spinner("Lade FAISS-Indizes..."):
    try:
        store_std = _store("standard", chosen_emb)
        store_opt = _store("optimiert", chosen_emb)
    except Exception as e:
        st.error(f"Fehler beim Indexbau: {e}")
        st.stop()


# ----------------------------------------------------------------- Pipelines


llm = _llm_client()
opt_settings = settings_panel.get_settings()
shared_settings = settings_panel.get_shared()

# Feste Zuordnung: Baseline = grober Korpus, Optimiert = fein/facettiert
# (entspricht der Hausarbeit; kein gemeinsames Umschalten mehr).

# Reranker einmalig vorwaermen, wenn der Toggle aktiv ist. Damit traegt
# der einmalige Modell-Load (~5-15s, Cache: 2 GB) nicht zur Latenz der
# ersten echten Anfrage bei.
if opt_settings.rerank:
    try:
        _warmup_reranker()
    except Exception as e:  # noqa: BLE001
        st.warning(
            f"Cross-Encoder konnte nicht vorgewaermt werden: {e}. "
            "Re-Ranking laeuft trotzdem - ggf. mit etwas Latenz beim ersten Request."
        )

pure_pipe = PureLLMPipeline(llm)
std_pipe = StandardRAGPipeline(llm, store_std, shared=shared_settings)
opt_pipe = OptimizedRAGPipeline(
    llm, store_opt, settings=opt_settings, shared=shared_settings
)

state_pure = chat_panel.get_state("col_pure")
state_std = chat_panel.get_state("col_standard")
state_opt = chat_panel.get_state("col_optimized")


# ----------------------------------------------------------------- 3-Spalten-Layout


col1, col2, col3 = st.columns(3, gap="medium")


def render_column(
    *,
    container,
    title: str,
    subtitle: str,
    css_class: str,
    state: chat_panel.ChatColumnState,
    settings_renderer=None,
) -> tuple:
    """Rendert Header + History und liefert Placeholders für Streaming + Debug."""
    with container:
        chat_panel.render_panel_header(
            title=title,
            subtitle=subtitle,
            css_class=css_class,
            state=state,
            settings_renderer=settings_renderer,
        )
        chat_panel.render_history(state, current_question=st.session_state.get("pending_question"))
        # Slot für die laufende Antwort + Statuszeile.
        if st.session_state.get("pending_question"):
            with st.chat_message("assistant"):
                status_ph = st.empty()
                answer_ph = st.empty()
        else:
            status_ph = st.empty()
            answer_ph = st.empty()

        # Debug-Panel (toggle)
        debug_open = st.session_state.get(f"{css_class}_show_debug", False)
        if debug_open:
            with st.expander("🔍 Debug-Informationen", expanded=True):
                debug_panel.render_debug(state.last_trace, key_prefix=css_class)
    return answer_ph, status_ph


pure_answer_ph, pure_status_ph = render_column(
    container=col1,
    title="① Pure LLM",
    subtitle="Kein Retrieval · nur parametrisches Wissen",
    css_class="pipeline-pure",
    state=state_pure,
)
std_answer_ph, std_status_ph = render_column(
    container=col2,
    title="② Standard RAG",
    subtitle="Retrieve-and-Read · grobe Semester-Chunks",
    css_class="pipeline-standard",
    state=state_std,
    settings_renderer=settings_panel.render_standard_settings,
)
opt_answer_ph, opt_status_ph = render_column(
    container=col3,
    title="③ Optimiertes RAG",
    subtitle="Multi-Facet · Re-Rank · CoT · Strukt. Prompting",
    css_class="pipeline-optimized",
    state=state_opt,
    settings_renderer=settings_panel.render_settings,
)


# ----------------------------------------------------------------- Globale Eingabe

prompt = st.chat_input(
    "Frage an den KI-Berater (z.B. 'Welches Modul lehrt Software Engineering 1 und wie viele ECTS?')",
    key="global_input",
)

if prompt:
    st.session_state["pending_question"] = prompt
    st.rerun()


# ----------------------------------------------------------------- Streaming-Run


pending_q: str | None = st.session_state.get("pending_question")

if pending_q:
    runs = [
        PipelineRun(
            column_id="pure",
            pipeline=pure_pipe,
            question=pending_q,
            history=state_pure.history.copy(),
            model=chosen_model,
            answer_placeholder=pure_answer_ph,
            status_placeholder=pure_status_ph,
        ),
        PipelineRun(
            column_id="standard",
            pipeline=std_pipe,
            question=pending_q,
            history=state_std.history.copy(),
            model=chosen_model,
            answer_placeholder=std_answer_ph,
            status_placeholder=std_status_ph,
        ),
        PipelineRun(
            column_id="optimized",
            pipeline=opt_pipe,
            question=pending_q,
            history=state_opt.history.copy(),
            model=chosen_model,
            answer_placeholder=opt_answer_ph,
            status_placeholder=opt_status_ph,
        ),
    ]

    results = run_parallel(runs)

    state_pure.add_turn(pending_q, results["pure"].answer, results["pure"].trace)
    state_std.add_turn(pending_q, results["standard"].answer, results["standard"].trace)
    state_opt.add_turn(pending_q, results["optimized"].answer, results["optimized"].trace)

    del st.session_state["pending_question"]
    st.rerun()
