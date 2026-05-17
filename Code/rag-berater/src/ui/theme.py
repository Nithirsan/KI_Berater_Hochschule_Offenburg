"""HSO-Branding: Farben, CSS-Tweaks und Header-Komponente."""
from __future__ import annotations

from pathlib import Path

import streamlit as st

from ..config import PATHS


HSO_RED = "#ff0000"
HSO_BLUE = "#131d6e"
HSO_BLUE_DARK = "#0a1247"
HSO_WHITE = "#ffffff"
HSO_GRAY = "#f5f6fa"


_CSS = f"""
<style>
:root {{
    --hso-red: {HSO_RED};
    --hso-blue: {HSO_BLUE};
    --hso-blue-dark: {HSO_BLUE_DARK};
    --hso-white: {HSO_WHITE};
    --hso-gray: {HSO_GRAY};
}}

/* Allgemein etwas ruhigerer Hintergrund + dunkle Standardschrift,
   damit weisse Texte auf weissem Grund (z.B. bei System-Dark-Mode) nicht
   mehr unsichtbar sind. */
.stApp {{
    background: var(--hso-white);
    color: #1e1e1e;
}}
.stApp, .stApp p, .stApp li, .stApp span, .stApp label,
.stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp h5, .stApp h6,
.stApp [data-testid="stMarkdownContainer"],
.stApp [data-testid="stChatMessage"] {{
    color: #1e1e1e;
}}
/* Header-Banner darf seine weisse Schrift behalten */
.hso-header, .hso-header * {{
    color: white !important;
}}
/* Buttons behalten ihre weisse Schrift auf blauem Grund */
.stButton > button, .stButton > button * {{
    color: white !important;
}}

/* Streamlit Buttons im HSO-Stil */
.stButton > button {{
    background: var(--hso-blue);
    color: white;
    border: 1px solid var(--hso-blue-dark);
    border-radius: 6px;
}}
.stButton > button:hover {{
    background: var(--hso-blue-dark);
    color: white;
    border-color: var(--hso-red);
}}

/* Primärbutton (form_submit_button etc.) */
.stButton > button[kind="primary"] {{
    background: var(--hso-red);
    border-color: #b30000;
}}
.stButton > button[kind="primary"]:hover {{
    background: #cc0000;
}}

/* Header-Banner */
.hso-header {{
    display: flex;
    align-items: center;
    gap: 18px;
    padding: 14px 18px;
    margin-bottom: 18px;
    background: linear-gradient(90deg, var(--hso-blue) 0%, var(--hso-blue-dark) 60%, var(--hso-red) 100%);
    color: white;
    border-radius: 10px;
    box-shadow: 0 2px 6px rgba(19, 29, 110, 0.15);
}}
.hso-header img {{
    height: 56px;
    background: white;
    padding: 4px 8px;
    border-radius: 6px;
}}
.hso-header h1 {{
    margin: 0;
    font-size: 22px;
    font-weight: 700;
    color: white;
}}
.hso-header p {{
    margin: 2px 0 0 0;
    font-size: 13px;
    opacity: 0.9;
}}

/* Chat-Spalten Cards */
.chat-card {{
    border: 1px solid #e2e4ee;
    border-radius: 10px;
    padding: 8px 12px;
    margin-bottom: 8px;
    background: var(--hso-white);
    color: #1e1e1e;
}}
.chat-card * {{
    color: inherit;
}}
.chat-card.pipeline-pure {{
    border-top: 4px solid #888888;
}}
.chat-card.pipeline-standard {{
    border-top: 4px solid var(--hso-blue);
}}
.chat-card.pipeline-optimized {{
    border-top: 4px solid var(--hso-red);
}}
.chat-card .pipeline-title {{
    font-weight: 700;
    color: var(--hso-blue) !important;
    font-size: 15px;
}}
.chat-card.pipeline-optimized .pipeline-title {{
    color: var(--hso-red) !important;
}}
.chat-card .pipeline-subtitle,
.pipeline-subtitle {{
    color: #555 !important;
    font-size: 12px;
    margin-top: -2px;
}}

/* Status-Badges */
.status-pill {{
    display: inline-block;
    padding: 2px 8px;
    border-radius: 999px;
    font-size: 11px;
    background: var(--hso-gray);
    color: #555;
    margin-right: 4px;
}}
.status-pill.facet {{ background: #eef0ff; color: var(--hso-blue); }}
.status-pill.rerank {{ background: #ffe6e6; color: var(--hso-red); }}
.status-pill.cot {{ background: #fff4e6; color: #b25e00; }}

/* Tabellen kompakter */
[data-testid="stDataFrame"] {{
    font-size: 13px;
}}
</style>
"""


def inject_theme() -> None:
    st.markdown(_CSS, unsafe_allow_html=True)


def render_header(subtitle: str = "") -> None:
    """Banner mit HSO-Logo und Titel."""
    logo_path = PATHS.assets / "logo.png"
    logo_html = ""
    if logo_path.exists():
        # Streamlit hat keine direkte URL für Asset-Files; wir nutzen Base64.
        import base64

        b64 = base64.b64encode(logo_path.read_bytes()).decode("utf-8")
        logo_html = f'<img src="data:image/png;base64,{b64}" alt="HSO" />'

    st.markdown(
        f"""
        <div class="hso-header">
            {logo_html}
            <div>
                <h1>RAG-Berater · Angewandte Informatik</h1>
                <p>{subtitle or 'Vergleich: Pure LLM · Standard RAG · Optimiertes RAG'}</p>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
