"""Testfragen-Pool: globale Optimiert-Varianten, Pure, Standard, Auswertung, CSV."""
from __future__ import annotations

import csv
import io
import importlib
from dataclasses import replace

import pandas as pd
import streamlit as st

from src.config import (
    DEFAULT_EMBEDDING_MODEL,
    DEFAULT_LLM_MODEL,
    EMBEDDING_MODELS,
    LLM_MODELS,
    has_api_key,
)
import src.testfragen_pool as _pool

importlib.reload(_pool)

from src.testfragen_stats import (
    aggregate_pipeline_overview,
    collect_notes_by_pipeline,
    pipeline_label_map,
)
from src.ui import settings_panel
from src.ui.theme import inject_theme, render_header

RATING_CHOICES: list[tuple[str, int | None]] = [
    ("— (nicht bewertet)", None),
    ("Falsch (0)", 0),
    ("Unvollständig (1)", 1),
    ("Korrekt (2)", 2),
    ("Sehr gut (3)", 3),
]

_SESSION_POOL = "testfragen_full_pool"


def _rating_choice_index(val: int | None) -> int:
    for i, (_, v) in enumerate(RATING_CHOICES):
        if v == val:
            return i
    return 0


def _generation_stats_caption(
    latency_ms: float | None,
    tokens_in: int | None,
    tokens_out: int | None,
    cost_usd: float | None,
    model: str | None,
) -> str | None:
    """Kurzzeile zu gespeicherter Generierung (Latenz, Tokens, geschaetzte Kosten, Modell)."""
    if latency_ms is None:
        return None
    ti = int(tokens_in) if tokens_in is not None else 0
    to = int(tokens_out) if tokens_out is not None else 0
    c = float(cost_usd) if cost_usd is not None else 0.0
    ml = (model or "").strip()
    tail = f" · {ml}" if ml else ""
    return f"{latency_ms:.0f} ms · {ti}+{to} Tok. · ~{c:.5f} USD{tail}"


def _toggle_summary(settings: dict) -> str:
    if not settings:
        return "—"
    tags: list[str] = []
    if settings.get("multi_facet"):
        tags.append("Facet")
    if settings.get("query_aware"):
        tags.append("QueryAware")
    if settings.get("rerank"):
        tags.append("ReRank")
    if settings.get("cot"):
        tags.append("CoT")
    if settings.get("structured_prompt"):
        tags.append("StruktPrompt")
    if settings.get("query_rewrite"):
        tags.append("QRewrite")
    if settings.get("hyde"):
        tags.append("HyDE")
    return ", ".join(tags) if tags else "(alle aus)"


def _count_missing_slots(it: dict, presets: list[dict]) -> int:
    n = 0
    if not (it.get("answer_pure") or "").strip():
        n += 1
    if not (it.get("answer_standard") or "").strip():
        n += 1
    va = it.get("variant_answers") or {}
    for pr in presets:
        if not isinstance(pr, dict):
            continue
        pid = pr.get("id")
        if not pid:
            continue
        blk = va.get(pid) if isinstance(va, dict) else None
        if not isinstance(blk, dict) or not (blk.get("answer") or "").strip():
            n += 1
    return n


def _sync_from_disk() -> dict:
    return _pool.load_pool()


def _pool_file_mtime() -> float:
    try:
        return _pool.POOL_PATH.stat().st_mtime
    except OSError:
        return 0.0


def _ensure_pool_loaded() -> dict:
    """Session-Pool mit Datei abgleichen (neue Fragen nach externem Speichern sichtbar)."""
    mtime = _pool_file_mtime()
    disk = _sync_from_disk()
    if _SESSION_POOL not in st.session_state:
        st.session_state[_SESSION_POOL] = disk
        st.session_state["testfragen_pool_mtime"] = mtime
        return disk
    last_mtime = st.session_state.get("testfragen_pool_mtime")
    cached = st.session_state[_SESSION_POOL]
    disk_n = len(disk.get("items") or [])
    cached_n = len(cached.get("items") or [])
    if last_mtime is None or mtime > float(last_mtime) or disk_n != cached_n:
        st.session_state[_SESSION_POOL] = disk
        st.session_state["testfragen_pool_mtime"] = mtime
        return disk
    return cached


def _persist_pool(pool: dict) -> None:
    _pool.save_pool(pool)
    st.session_state[_SESSION_POOL] = pool
    st.session_state["testfragen_pool_mtime"] = _pool_file_mtime()


def _clear_readonly_answer_widgets() -> None:
    for k in list(st.session_state.keys()):
        if not isinstance(k, str):
            continue
        if k.startswith("disp_p_") or k.startswith("disp_s_") or k.startswith("disp_o_"):
            del st.session_state[k]


def _clear_preset_name_widget_keys() -> None:
    for k in list(st.session_state.keys()):
        if not isinstance(k, str):
            continue
        if k.startswith("pv_name_") or k.startswith("pv_desc_"):
            del st.session_state[k]


st.set_page_config(
    page_title="RAG-Berater · Testfragen",
    page_icon="assets/logo.png",
    layout="wide",
)
inject_theme()
render_header("Testfragen-Pool · Pure · Standard · globale Optimiert-Varianten")

if not has_api_key():
    st.error("OPENAI_API_KEY fehlt – siehe README.")
    st.stop()

_ensure_pool_loaded()

POOL_PATH = _pool.POOL_PATH
_n_items = len(st.session_state[_SESSION_POOL].get("items") or [])

st.caption(
    f"Datei: `{POOL_PATH}` — **{_n_items} Fragen** im Pool. "
    "**Globale Varianten** gelten für alle Fragen; Antworten bleiben erhalten, solange die Variante nicht gelöscht wird."
)


def _clear_new_variant_dialog_keys() -> None:
    for k in list(st.session_state.keys()):
        if not isinstance(k, str):
            continue
        if k.startswith("tf_nv_dlg_") or k == "tf_nv_wiz_opt":
            st.session_state.pop(k, None)


@st.dialog("Neue Variante anlegen", width="large")
def open_new_variant_dialog() -> None:
    """Dialog: Name + Optimiert-Pipeline-Konfiguration (kein Freitext für Toggles)."""
    if "tf_nv_wiz_opt" not in st.session_state:
        st.session_state["tf_nv_wiz_opt"] = replace(settings_panel.get_settings())
    o = st.session_state["tf_nv_wiz_opt"]

    st.markdown("**Name der Variante**")
    st.text_input(
        "Name",
        key="tf_nv_dlg_variant_name",
        placeholder="z. B. Paper-Konfiguration",
        label_visibility="collapsed",
    )
    st.markdown("**Beschreibung (optional)**")
    st.text_area(
        "Beschreibung",
        key="tf_nv_dlg_variant_desc",
        placeholder="Kurz: wofür diese Variante gedacht ist (z. B. Ablation, Paper-Preset, HyDE-Tests …)",
        height=90,
        label_visibility="collapsed",
    )
    st.markdown("---")
    st.markdown("**Konfiguration (Optimiert-RAG)**")
    settings_panel.render_optimized_pipeline_settings(o, "tf_nv_dlg")
    st.caption(
        "Es wird nur eine **neue** Variante angelegt. Bereits gespeicherte Antworten "
        "aller Fragen und anderer Varianten bleiben unverändert."
    )
    c1, c2 = st.columns(2)
    with c1:
        if st.button("Variante speichern", type="primary", key="tf_nv_dlg_save"):
            pool_d = st.session_state[_SESSION_POOL]
            prs = pool_d["variant_presets"]
            nm = (st.session_state.get("tf_nv_dlg_variant_name") or "").strip()
            if not nm:
                st.warning("Bitte einen Namen eingeben.")
            else:
                desc = (st.session_state.get("tf_nv_dlg_variant_desc") or "").strip()
                prs.append(_pool.new_variant_preset(nm, o.to_dict(), desc))
                _persist_pool(pool_d)
                _clear_new_variant_dialog_keys()
                st.rerun()
    with c2:
        if st.button("Abbrechen", key="tf_nv_dlg_cancel"):
            _clear_new_variant_dialog_keys()
            st.rerun()


with st.expander("Modell & gemeinsame RAG-Settings", expanded=False):
    c1, c2 = st.columns(2)
    with c1:
        model = st.selectbox(
            "LLM-Modell",
            options=[m["id"] for m in LLM_MODELS],
            index=[m["id"] for m in LLM_MODELS].index(
                st.session_state.get("tf_llm_model", DEFAULT_LLM_MODEL)
            ),
            format_func=lambda mid: next(m["label"] for m in LLM_MODELS if m["id"] == mid),
            key="tf_llm_model",
        )
    with c2:
        embedding = st.selectbox(
            "Embedding-Modell",
            options=[m["id"] for m in EMBEDDING_MODELS],
            index=[m["id"] for m in EMBEDDING_MODELS].index(
                st.session_state.get("tf_emb_model", DEFAULT_EMBEDDING_MODEL)
            ),
            format_func=lambda eid: next(m["label"] for m in EMBEDDING_MODELS if m["id"] == eid),
            key="tf_emb_model",
        )
    st.markdown(
        "**Hinweis:** Die Optimiert-Toggles unten bestimmen den **Snapshot** für neue globale Varianten "
        "und für „Settings aus UI übernehmen“ bei bestehenden Varianten."
    )
    settings_panel.render_settings()

st.divider()

tab_fragen, tab_stats = st.tabs(["Fragen", "Auswertung"])

with tab_fragen:
    pool = st.session_state[_SESSION_POOL]
    presets: list[dict] = pool["variant_presets"]
    items: list[dict] = pool["items"]

    col_a, col_b = st.columns([3, 1])
    with col_a:
        new_q = st.text_input("Neue Testfrage", placeholder="z. B. Wie viele ECTS hat AI-13?", key="tf_new_q")
    with col_b:
        st.write("")
        st.write("")
        if st.button("Frage hinzufügen", type="primary"):
            if new_q and new_q.strip():
                items.append(_pool.new_item(new_q.strip()))
                _persist_pool(pool)
                if "tf_new_q" in st.session_state:
                    del st.session_state["tf_new_q"]
                st.rerun()
            else:
                st.warning("Bitte eine nicht-leere Frage eingeben.")

    if st.button("Aus Datei neu laden (verwirft ungespeicherte UI-Änderungen)", key="tf_reload"):
        st.session_state[_SESSION_POOL] = _sync_from_disk()
        st.session_state["testfragen_pool_mtime"] = _pool_file_mtime()
        _clear_readonly_answer_widgets()
        _clear_preset_name_widget_keys()
        if "_pv_del_target" in st.session_state:
            del st.session_state["_pv_del_target"]
        st.rerun()

    st.subheader("Globale Optimiert-Varianten")
    st.caption(
        "Namen, optionale Beschreibung und Toggles sind **projektweit** einmal definiert. "
        "Name, Beschreibung oder Settings zu ändern **löscht keine** bereits erzeugten Antworttexte. "
        "Nur **Löschen** einer Variante entfernt deren Spalte inkl. gespeicherter Antworten."
    )

    exp_var = st.expander("Varianten anlegen und verwalten", expanded=len(presets) == 0)
    with exp_var:
        for pr in presets:
            pid = str(pr.get("id") or "")
            if not pid:
                continue
            nk = f"pv_name_{pid}"
            if nk not in st.session_state:
                st.session_state[nk] = pr.get("name") or ""
            dk = f"pv_desc_{pid}"
            if dk not in st.session_state:
                st.session_state[dk] = pr.get("description") or ""

        if st.button(
            "Neue Variante anlegen …",
            key="tf_open_new_variant_dlg",
            type="primary",
            help="Öffnet einen Dialog: Name eingeben und Optimiert-RAG per Toggles/Slider konfigurieren.",
        ):
            st.session_state["tf_nv_wiz_opt"] = replace(settings_panel.get_settings())
            st.session_state.pop("tf_nv_dlg_variant_name", None)
            st.session_state.pop("tf_nv_dlg_variant_desc", None)
            open_new_variant_dialog()

        for pr in presets:
            pid = str(pr.get("id") or "")
            if not pid:
                continue
            with st.container(border=True):
                r1, r2, r3, r4, r5 = st.columns([2, 2, 2, 1, 1])
                with r1:
                    st.text_input(
                        "Anzeigename",
                        key=f"pv_name_{pid}",
                        label_visibility="collapsed",
                    )
                with r2:
                    if st.button("Speichern", key=f"pv_nsave_{pid}", help="Name und Beschreibung übernehmen."):
                        pr["name"] = (st.session_state.get(f"pv_name_{pid}") or "").strip() or pr.get("name") or "Variante"
                        pr["description"] = (st.session_state.get(f"pv_desc_{pid}") or "").strip()
                        _persist_pool(pool)
                        st.rerun()
                with r3:
                    if st.button("Settings aus UI", key=f"pv_snap_{pid}", help="Optimiert-Toggles in diese Variante übernehmen (Antworttexte bleiben)."):
                        pr["settings"] = dict(settings_panel.get_settings().to_dict())
                        _persist_pool(pool)
                        _clear_readonly_answer_widgets()
                        st.rerun()
                with r4:
                    st.caption(_toggle_summary(pr.get("settings") or {}))
                with r5:
                    if st.button("Löschen", key=f"pv_del_{pid}"):
                        st.session_state["_pv_del_target"] = pid
                        st.rerun()
                st.text_area(
                    "Beschreibung (optional)",
                    key=f"pv_desc_{pid}",
                    height=72,
                    label_visibility="collapsed",
                    placeholder="Optional: Zweck der Variante für die Auswertung / Hausarbeit",
                )

    tid = st.session_state.get("_pv_del_target")
    if tid:
        n_ans = sum(
            1
            for it0 in items
            if (str(((it0.get("variant_answers") or {}).get(str(tid)) or {}).get("answer") or "").strip())
        )
        st.warning(
            f"Variante `{str(tid)[:8]}…` wirklich löschen? "
            f"Betroffene Fragen mit Antwort in dieser Spalte: **{n_ans}**."
        )
        b_y, b_n = st.columns(2)
        with b_y:
            if st.button("Endgültig löschen", type="primary", key="_pv_del_go"):
                pool["variant_presets"] = [p for p in presets if str(p.get("id")) != str(tid)]
                for it0 in pool["items"]:
                    va = it0.setdefault("variant_answers", {})
                    if isinstance(va, dict):
                        va.pop(str(tid), None)
                st.session_state.pop("_pv_del_target", None)
                _persist_pool(pool)
                _clear_readonly_answer_widgets()
                _clear_preset_name_widget_keys()
                st.rerun()
        with b_n:
            if st.button("Abbrechen", key="_pv_del_abort"):
                st.session_state.pop("_pv_del_target", None)
                st.rerun()

    def _fill_missing_for_all_questions() -> None:
        p = st.session_state[_SESSION_POOL]
        shared = settings_panel.get_shared()
        plist = p["variant_presets"]
        n = len(p["items"])
        bar = st.progress(0.0)
        for i, it in enumerate(p["items"]):
            _pool.fill_missing_answers(it, embedding, shared, model, plist)
            bar.progress((i + 1) / max(n, 1))
        bar.empty()
        _persist_pool(p)
        _clear_readonly_answer_widgets()

    st.subheader("Fragen und Antworten")

    if items:
        st.caption(
            "Leere Antworten werden nur per API gefüllt. Bewertungen & Notizen: Formular pro Frage mit **Speichern**."
        )
        if st.button(
            "Fehlende Antworten für alle Fragen generieren",
            type="primary",
            key="tf_fill_all_top",
        ):
            _fill_missing_for_all_questions()
            st.success("Alle fehlenden Antworten wurden nachgezogen.")
            st.rerun()

    if not items:
        st.info("Noch keine Testfragen. Oben eine Frage anlegen.")
    else:
        if not presets:
            st.warning(
                "Noch keine globale Optimiert-Variante — es werden nur **Pure LLM** und **Standard RAG** angezeigt. "
                "Zusätzliche Spalten: unter „Varianten anlegen und verwalten“."
            )
        for idx, it in enumerate(items):
            with st.container(border=True):
                h1, h2 = st.columns([4, 1])
                with h1:
                    st.markdown(f"**{idx + 1}.** {it.get('question', '')}")
                with h2:
                    if st.button("Eintrag löschen", key=f"tf_del_{it['id']}"):
                        items.pop(idx)
                        _persist_pool(pool)
                        st.rerun()

                ncols = 2 + len(presets)
                cols = st.columns(ncols)
                with cols[0]:
                    st.caption("Pure LLM")
                    st.text_area(
                        "pure_ans",
                        value=it.get("answer_pure") or "",
                        height=100,
                        disabled=True,
                        key=f"disp_p_{it['id']}",
                        label_visibility="collapsed",
                    )
                    _cp = _generation_stats_caption(
                        it.get("latency_ms_pure"),
                        it.get("tokens_in_pure"),
                        it.get("tokens_out_pure"),
                        it.get("cost_usd_est_pure"),
                        it.get("model_pure"),
                    )
                    if _cp:
                        st.caption(_cp)
                with cols[1]:
                    st.caption("Standard RAG")
                    st.text_area(
                        "std_ans",
                        value=it.get("answer_standard") or "",
                        height=100,
                        disabled=True,
                        key=f"disp_s_{it['id']}",
                        label_visibility="collapsed",
                    )
                    _cs = _generation_stats_caption(
                        it.get("latency_ms_standard"),
                        it.get("tokens_in_standard"),
                        it.get("tokens_out_standard"),
                        it.get("cost_usd_est_standard"),
                        it.get("model_standard"),
                    )
                    if _cs:
                        st.caption(_cs)
                for j, pr in enumerate(presets):
                    pid = str(pr.get("id") or "")
                    if not pid:
                        continue
                    blk = _pool.variant_answer_block(it, pid)
                    with cols[2 + j]:
                        st.caption(pr.get("name") or "Variante")
                        desc_txt = (pr.get("description") or "").strip()
                        if desc_txt:
                            st.caption(desc_txt[:120] + ("…" if len(desc_txt) > 120 else ""))
                        st.text_area(
                            f"opt_{pid}",
                            value=blk.get("answer") or "",
                            height=100,
                            disabled=True,
                            key=f"disp_o_{it['id']}_{pid}",
                            label_visibility="collapsed",
                        )
                        _co = _generation_stats_caption(
                            blk.get("latency_ms"),
                            blk.get("tokens_in"),
                            blk.get("tokens_out"),
                            blk.get("cost_usd_est"),
                            blk.get("model"),
                        )
                        if _co:
                            st.caption(_co)
                        if st.button("Antwort generieren", key=f"tg_{it['id']}_{pid}"):
                            shared = settings_panel.get_shared()
                            _pool.fill_missing_answers(
                                it,
                                embedding,
                                shared,
                                model,
                                presets,
                                only_variant_preset_id=pid,
                            )
                            _persist_pool(pool)
                            _clear_readonly_answer_widgets()
                            st.rerun()

                b1, b2 = st.columns(2)
                with b1:
                    if st.button(
                        "Fehlende Antworten für diese Frage generieren",
                        key=f"tf_fill_{it['id']}",
                    ):
                        shared = settings_panel.get_shared()
                        _pool.fill_missing_answers(it, embedding, shared, model, presets)
                        _persist_pool(pool)
                        _clear_readonly_answer_widgets()
                        st.rerun()
                with b2:
                    st.caption(f"Offene Antwort-Slots: {_count_missing_slots(it, presets)}")

                with st.form(key=f"tf_form_{it['id']}"):
                    st.markdown("**Bewertung & Fehler-Notiz**")
                    i_rp = st.selectbox(
                        "Bewertung Pure LLM",
                        options=list(range(len(RATING_CHOICES))),
                        format_func=lambda i: RATING_CHOICES[i][0],
                        index=_rating_choice_index(it.get("rating_pure")),
                        key=f"f_{it['id']}_rp",
                    )
                    np = st.text_area(
                        "Notiz Pure",
                        value=it.get("note_pure") or "",
                        height=70,
                        key=f"f_{it['id']}_np",
                    )
                    i_rs = st.selectbox(
                        "Bewertung Standard RAG",
                        options=list(range(len(RATING_CHOICES))),
                        format_func=lambda i: RATING_CHOICES[i][0],
                        index=_rating_choice_index(it.get("rating_standard")),
                        key=f"f_{it['id']}_rs",
                    )
                    ns = st.text_area(
                        "Notiz Standard",
                        value=it.get("note_standard") or "",
                        height=70,
                        key=f"f_{it['id']}_ns",
                    )

                    for pr in presets:
                        pid = str(pr.get("id") or "")
                        if not pid:
                            continue
                        blk = _pool.variant_answer_block(it, pid)
                        st.divider()
                        st.markdown(f"**{pr.get('name') or 'Variante'}** (`{pid[:8]}…`)")
                        dshow = (pr.get("description") or "").strip()
                        if dshow:
                            st.caption(dshow[:300] + ("…" if len(dshow) > 300 else ""))
                        st.selectbox(
                            f"Bewertung ({pid[:8]})",
                            options=list(range(len(RATING_CHOICES))),
                            format_func=lambda i: RATING_CHOICES[i][0],
                            index=_rating_choice_index(blk.get("rating")),
                            key=f"f_{it['id']}_ro_{pid}",
                        )
                        st.text_area(
                            f"Notiz ({pid[:8]})",
                            value=blk.get("note") or "",
                            height=70,
                            key=f"f_{it['id']}_no_{pid}",
                        )

                    submitted = st.form_submit_button("Bewertungen & Notizen speichern")
                    if submitted:
                        it["rating_pure"] = RATING_CHOICES[st.session_state[f"f_{it['id']}_rp"]][1]
                        it["note_pure"] = st.session_state[f"f_{it['id']}_np"]
                        it["rating_standard"] = RATING_CHOICES[st.session_state[f"f_{it['id']}_rs"]][1]
                        it["note_standard"] = st.session_state[f"f_{it['id']}_ns"]
                        for pr in presets:
                            pid = str(pr.get("id") or "")
                            if not pid:
                                continue
                            blk = _pool.variant_answer_block(it, pid)
                            rk = f"f_{it['id']}_ro_{pid}"
                            nk = f"f_{it['id']}_no_{pid}"
                            if rk in st.session_state:
                                blk["rating"] = RATING_CHOICES[st.session_state[rk]][1]
                            if nk in st.session_state:
                                blk["note"] = st.session_state[nk]
                        _persist_pool(pool)
                        st.success("Gespeichert.")
                        st.rerun()

        if st.button(
            "Fehlende Antworten für alle Fragen generieren",
            type="secondary",
            key="tf_fill_all_bottom",
            help="Identisch zum Button oben.",
        ):
            _fill_missing_for_all_questions()
            st.success("Alle fehlenden Antworten wurden nachgezogen.")
            st.rerun()

        buf = io.StringIO()
        w = csv.writer(buf)
        w.writerow(
            [
                "Frage",
                "Pipeline",
                "Varianten_Label",
                "Varianten_Beschreibung",
                "Antwort",
                "Latenz_ms",
                "Tokens_in",
                "Tokens_out",
                "Kosten_USD_schaetzung",
                "Modell_Generierung",
                "Bewertung",
                "Notiz",
            ]
        )
        for it2 in items:
            qn = it2.get("question", "")
            w.writerow(
                [
                    qn,
                    "pure",
                    "",
                    "",
                    it2.get("answer_pure") or "",
                    it2.get("latency_ms_pure") if it2.get("latency_ms_pure") is not None else "",
                    it2.get("tokens_in_pure") if it2.get("tokens_in_pure") is not None else "",
                    it2.get("tokens_out_pure") if it2.get("tokens_out_pure") is not None else "",
                    it2.get("cost_usd_est_pure") if it2.get("cost_usd_est_pure") is not None else "",
                    it2.get("model_pure") or "",
                    it2.get("rating_pure"),
                    it2.get("note_pure") or "",
                ]
            )
            w.writerow(
                [
                    qn,
                    "standard",
                    "",
                    "",
                    it2.get("answer_standard") or "",
                    it2.get("latency_ms_standard") if it2.get("latency_ms_standard") is not None else "",
                    it2.get("tokens_in_standard") if it2.get("tokens_in_standard") is not None else "",
                    it2.get("tokens_out_standard") if it2.get("tokens_out_standard") is not None else "",
                    it2.get("cost_usd_est_standard") if it2.get("cost_usd_est_standard") is not None else "",
                    it2.get("model_standard") or "",
                    it2.get("rating_standard"),
                    it2.get("note_standard") or "",
                ]
            )
            va = it2.get("variant_answers") or {}
            for pr in presets:
                pid = str(pr.get("id") or "")
                if not pid:
                    continue
                blk = va.get(pid) if isinstance(va, dict) else None
                if not isinstance(blk, dict):
                    blk = {}
                w.writerow(
                    [
                        qn,
                        "optimized",
                        pr.get("name") or "",
                        (pr.get("description") or "").strip(),
                        blk.get("answer") or "",
                        blk.get("latency_ms") if blk.get("latency_ms") is not None else "",
                        blk.get("tokens_in") if blk.get("tokens_in") is not None else "",
                        blk.get("tokens_out") if blk.get("tokens_out") is not None else "",
                        blk.get("cost_usd_est") if blk.get("cost_usd_est") is not None else "",
                        blk.get("model") or "",
                        blk.get("rating"),
                        blk.get("note") or "",
                    ]
                )
        st.download_button(
            label="CSV herunterladen (Langform)",
            data=buf.getvalue().encode("utf-8-sig"),
            file_name="testfragen_export.csv",
            mime="text/csv",
            key="tf_csv_dl",
        )

with tab_stats:
    pool_s = st.session_state[_SESSION_POOL]
    presets_s: list[dict] = pool_s["variant_presets"]
    items_s: list[dict] = pool_s["items"]

    st.subheader("Auswertung: Bewertungen und Generierung")
    st.caption(
        "Bewertungen: Skala 0–3. **Punktesumme** = Summe der gewichteten Stufen (z. B. 2×3 + 1×2 = 8). "
        "**Ø Latenz / Ø Kosten / Ø Tokens**: Mittelwert nur über Fragen mit gespeicherter Metrik (nach Generierung). "
        "**Σ Kosten**: Summe der geschätzten USD-Werte (Modellpreise, grob)."
    )
    rows_ov = aggregate_pipeline_overview(presets_s, items_s)
    if not rows_ov:
        st.info("Keine Fragen im Pool.")
    else:
        df_stats = pd.DataFrame(
            [
                {
                    "Pipeline": r["label"],
                    "Kurz-ID": r.get("subtitle", ""),
                    "Falsch (0)": r[0],
                    "Unvollständig (1)": r[1],
                    "Korrekt (2)": r[2],
                    "Sehr gut (3)": r[3],
                    "Bewertet gesamt": r["bewertet"],
                    "Punktesumme": r["rating_sum"],
                    "Ø Bewertung": round(r["rating_mean"], 2) if r.get("rating_mean") is not None else None,
                    "Ø Latenz (ms)": round(r["mean_latency_ms"], 1) if r.get("mean_latency_ms") is not None else None,
                    "Σ Kosten (USD)": round(r["total_cost_usd_est"], 6) if r.get("total_cost_usd_est") is not None else None,
                    "Ø Kosten (USD)": round(r["mean_cost_usd_est"], 6) if r.get("mean_cost_usd_est") is not None else None,
                    "Ø Tokens in": round(r["mean_tokens_in"], 1) if r.get("mean_tokens_in") is not None else None,
                    "Ø Tokens out": round(r["mean_tokens_out"], 1) if r.get("mean_tokens_out") is not None else None,
                }
                for r in rows_ov
            ]
        )
        st.dataframe(
            df_stats,
            use_container_width=True,
            hide_index=True,
            column_config={
                "Ø Bewertung": st.column_config.NumberColumn(format="%.2f"),
                "Ø Latenz (ms)": st.column_config.NumberColumn(format="%.1f"),
                "Σ Kosten (USD)": st.column_config.NumberColumn(format="%.6f"),
                "Ø Kosten (USD)": st.column_config.NumberColumn(format="%.6f"),
                "Ø Tokens in": st.column_config.NumberColumn(format="%.1f"),
                "Ø Tokens out": st.column_config.NumberColumn(format="%.1f"),
            },
        )
        st.caption(
            "Ohne generierte Antworten mit Metrik bleiben Ø-Spalten leer. Bewertungen ohne Metrik "
            "fließen nur in Häufigkeiten, Punktesumme und Ø Bewertung ein."
        )

    st.subheader("Fehler-Notizen nach Pipeline")
    labels = pipeline_label_map(presets_s, items_s)
    notes_map = collect_notes_by_pipeline(presets_s, items_s)
    order_keys = ["pure", "standard"] + sorted(
        [k for k in notes_map if k.startswith("opt:")],
        key=lambda k: labels.get(k, k),
    )
    any_notes = False
    for key in order_keys:
        lst = notes_map.get(key) or []
        if not lst:
            continue
        any_notes = True
        with st.expander(labels.get(key, key), expanded=False):
            for entry in lst:
                st.markdown(f"**Frage:** {entry['question'][:200]}{'…' if len(entry['question']) > 200 else ''}")
                st.caption(f"Bewertung (Zahl): {entry['rating']}")
                st.write(entry["note"])
                st.divider()
    if not any_notes and items_s:
        st.caption("Noch keine Notizen eingetragen.")
