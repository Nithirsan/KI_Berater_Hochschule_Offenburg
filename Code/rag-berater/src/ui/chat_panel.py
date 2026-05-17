"""Eine Chat-Spalte (eine der drei Pipelines).

Aufbau:
- Titel + Untertitel (CSS-Card mit Pipeline-Farbe)
- Optionaler Settings-Popover (nur für Optimized)
- Debug-Popover (für alle Pipelines)
- Verlauf der bisherigen Turns
- Platzhalter für die aktuell streamende Antwort + Statuszeile
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import streamlit as st

from ..pipelines.base import ChatMessage, PipelineTrace


@dataclass
class ChatColumnState:
    """Persistenter Zustand pro Spalte (in st.session_state)."""

    history: list[ChatMessage] = field(default_factory=list)
    last_trace: PipelineTrace | None = None
    last_status: str = ""

    def add_turn(self, user_question: str, answer: str, trace: PipelineTrace | None) -> None:
        self.history.append(ChatMessage(role="user", content=user_question))
        self.history.append(ChatMessage(role="assistant", content=answer))
        self.last_trace = trace

    def reset(self) -> None:
        self.history.clear()
        self.last_trace = None
        self.last_status = ""


def get_state(key: str) -> ChatColumnState:
    if key not in st.session_state:
        st.session_state[key] = ChatColumnState()
    return st.session_state[key]


def render_history(state: ChatColumnState, current_question: str | None = None) -> None:
    """Rendert die bisherigen Turns als Chat-Bubbles."""
    for msg in state.history:
        with st.chat_message(msg.role):
            st.markdown(msg.content)
    if current_question and (
        not state.history or state.history[-1].content != current_question
    ):
        with st.chat_message("user"):
            st.markdown(current_question)


def render_panel_header(
    *,
    title: str,
    subtitle: str,
    css_class: str,
    state: ChatColumnState,
    settings_renderer: Callable[[], None] | None = None,
) -> None:
    """Header der Spalte mit Titel und kompakten Toolbar-Buttons."""
    st.markdown(
        f'<div class="chat-card {css_class}">'
        f'<div class="pipeline-title">{title}</div>'
        f'<div class="pipeline-subtitle">{subtitle}</div>'
        f"</div>",
        unsafe_allow_html=True,
    )

    cols = st.columns([1, 1, 1, 4])
    debug_key = f"{css_class}_debug_btn"
    settings_key = f"{css_class}_settings_btn"
    reset_key = f"{css_class}_reset_btn"

    with cols[0]:
        if st.button("🔍 Debug", key=debug_key, use_container_width=True):
            st.session_state[f"{css_class}_show_debug"] = not st.session_state.get(
                f"{css_class}_show_debug", False
            )

    if settings_renderer is not None:
        with cols[1]:
            if st.button("⚙️ Settings", key=settings_key, use_container_width=True):
                st.session_state[f"{css_class}_show_settings"] = not st.session_state.get(
                    f"{css_class}_show_settings", False
                )

    with cols[2]:
        if st.button("♻️ Reset", key=reset_key, use_container_width=True):
            state.reset()

    # Settings-Popover (per State togglable)
    if settings_renderer is not None and st.session_state.get(f"{css_class}_show_settings", False):
        with st.expander("⚙️ Optimierungs-Einstellungen", expanded=True):
            settings_renderer()
