"""Persistente Testfragen-Liste mit globalen Optimiert-Varianten.

Speicherort: ``data/testfragen_pool.json`` unter dem Projektroot.

JSON-Root::

    {
      "variant_presets": [
        {"id": "<uuid>", "name": "Anzeigename", "description": "", "settings": { ... }}
      ],
      "items": [
        {
          "id": "...",
          "question": "...",
          "answer_pure", "answer_standard": null | str,
          "latency_ms_pure", "latency_ms_standard": null | float (Generierung),
          "tokens_in_pure", "tokens_out_pure", "cost_usd_est_pure", "model_pure": null | Wert,
          "tokens_in_standard", "tokens_out_standard", "cost_usd_est_standard", "model_standard": null | Wert,
          "rating_pure", "rating_standard": null | 0..3,
          "note_pure", "note_standard": str,
          "variant_answers": {
            "<preset-id>": {
              "answer": null | str,
              "latency_ms", "tokens_in", "tokens_out", "cost_usd_est", "model": Generierungsmetriken,
              "rating": null | 0..3,
              "note": str
            }
          }
        }
      ]
    }

Legacy ``optimized_runs`` pro Item wird beim Laden automatisch in
``variant_presets`` (dedupliziert nach Settings+Label) und
``variant_answers`` migriert; bestehende Antworten bleiben erhalten.

Bewertung: 0=Falsch, 1=Unvollstaendig, 2=Korrekt, 3=Sehr gut; ``null`` = noch nicht bewertet.
"""
from __future__ import annotations

import json
import uuid
from dataclasses import fields
from typing import Any

from .config import PROJECT_ROOT
from .pipelines.optimized_rag import OptimizedSettings

POOL_PATH = PROJECT_ROOT / "data" / "testfragen_pool.json"

DEFAULT_SETTINGS_SNAPSHOT: dict[str, Any] = OptimizedSettings().to_dict()


def _generation_metrics_from_eval(ea: Any, model: str) -> dict[str, Any]:
    """Latenz (Pipeline gesamt), Token-Summen und geschaetzte Kosten aus ``EvalAnswer.trace``."""
    tr = ea.trace
    llm = tr.llm_trace
    return {
        "latency_ms": float(tr.total_latency_ms or 0.0),
        "tokens_in": int(llm.total_input_tokens),
        "tokens_out": int(llm.total_output_tokens),
        "cost_usd_est": float(llm.total_cost_usd),
        "model": str(model),
    }


def _apply_generation_pure(item: dict, ea: Any, model: str) -> None:
    m = _generation_metrics_from_eval(ea, model)
    item["answer_pure"] = ea.answer
    item["latency_ms_pure"] = m["latency_ms"]
    item["tokens_in_pure"] = m["tokens_in"]
    item["tokens_out_pure"] = m["tokens_out"]
    item["cost_usd_est_pure"] = m["cost_usd_est"]
    item["model_pure"] = m["model"]


def _apply_generation_standard(item: dict, ea: Any, model: str) -> None:
    m = _generation_metrics_from_eval(ea, model)
    item["answer_standard"] = ea.answer
    item["latency_ms_standard"] = m["latency_ms"]
    item["tokens_in_standard"] = m["tokens_in"]
    item["tokens_out_standard"] = m["tokens_out"]
    item["cost_usd_est_standard"] = m["cost_usd_est"]
    item["model_standard"] = m["model"]


def _apply_generation_variant_block(blk: dict, ea: Any, model: str) -> None:
    m = _generation_metrics_from_eval(ea, model)
    blk["answer"] = ea.answer
    blk["latency_ms"] = m["latency_ms"]
    blk["tokens_in"] = m["tokens_in"]
    blk["tokens_out"] = m["tokens_out"]
    blk["cost_usd_est"] = m["cost_usd_est"]
    blk["model"] = m["model"]


def normalize_item_generation_metrics(item: dict) -> None:
    """Fehlende Metrik-Felder (aeltere Pool-Dateien) mit null auffuellen."""
    if not isinstance(item, dict):
        return
    for suffix in ("pure", "standard"):
        item.setdefault(f"latency_ms_{suffix}", None)
        item.setdefault(f"tokens_in_{suffix}", None)
        item.setdefault(f"tokens_out_{suffix}", None)
        item.setdefault(f"cost_usd_est_{suffix}", None)
        item.setdefault(f"model_{suffix}", None)
    va = item.get("variant_answers")
    if not isinstance(va, dict):
        return
    for blk in va.values():
        if isinstance(blk, dict):
            blk.setdefault("latency_ms", None)
            blk.setdefault("tokens_in", None)
            blk.setdefault("tokens_out", None)
            blk.setdefault("cost_usd_est", None)
            blk.setdefault("model", None)


def _optimized_settings_from_dict(d: dict | None) -> OptimizedSettings:
    if not d:
        return OptimizedSettings()
    names = {f.name for f in fields(OptimizedSettings)}
    kwargs = {k: d[k] for k in names if k in d}
    return OptimizedSettings(**kwargs)


def _is_empty(val: str | None) -> bool:
    return val is None or (isinstance(val, str) and not val.strip())


def _run_signature(settings: dict, label: str) -> str:
    return json.dumps(
        {"label": (label or "").strip(), "settings": settings or {}},
        sort_keys=True,
        default=str,
    )


def _merge_variant_block(into: dict, src: dict) -> None:
    """Zwei Bloecke fuer dieselbe Preset-ID innerhalb eines Items zusammenfuehren."""
    if not _is_empty(src.get("answer")) and _is_empty(into.get("answer")):
        into["answer"] = src.get("answer")
    if into.get("rating") is None and src.get("rating") is not None:
        into["rating"] = src.get("rating")
    sn = (src.get("note") or "").strip()
    on = (into.get("note") or "").strip()
    if sn and sn not in on:
        into["note"] = f"{on} | {sn}".strip(" |") if on else sn


def migrate_file_v2(data: dict[str, Any]) -> dict[str, Any]:
    """Wandelt Legacy ``optimized_runs`` in globale Presets + ``variant_answers`` um."""
    items = data.get("items")
    if not isinstance(items, list):
        items = []
    presets = data.get("variant_presets")
    if not isinstance(presets, list):
        presets = []

    needs = False
    for it in items:
        if not isinstance(it, dict):
            continue
        runs = it.get("optimized_runs")
        if isinstance(runs, list) and len(runs) > 0:
            needs = True
            break
    if not needs:
        data["items"] = items
        data["variant_presets"] = presets
        return data

    sig_to_pid: dict[str, str] = {}
    for p in presets:
        if not isinstance(p, dict) or not p.get("id"):
            continue
        sig = _run_signature(p.get("settings") or {}, str(p.get("name") or ""))
        sig_to_pid.setdefault(sig, str(p["id"]))

    out_presets: list[dict[str, Any]] = [dict(x) for x in presets if isinstance(x, dict)]

    for it in items:
        if not isinstance(it, dict):
            continue
        runs = it.get("optimized_runs")
        if not isinstance(runs, list) or not runs:
            it.setdefault("variant_answers", {})
            it.pop("optimized_runs", None)
            continue

        va = it.get("variant_answers")
        if not isinstance(va, dict):
            va = {}

        for run in runs:
            if not isinstance(run, dict):
                continue
            label = (run.get("label") or "").strip() or "Variante"
            settings = dict(run.get("settings") or {})
            sig = _run_signature(settings, label)
            if sig not in sig_to_pid:
                pid = str(uuid.uuid4())
                sig_to_pid[sig] = pid
                out_presets.append({"id": pid, "name": label, "description": "", "settings": settings})
            pid = sig_to_pid[sig]
            blk = {
                "answer": run.get("answer"),
                "rating": run.get("rating"),
                "note": (run.get("note") or "") if isinstance(run.get("note"), str) else "",
                "latency_ms": None,
                "tokens_in": None,
                "tokens_out": None,
                "cost_usd_est": None,
                "model": None,
            }
            if pid in va:
                _merge_variant_block(va[pid], blk)
            else:
                va[pid] = blk

        it["variant_answers"] = va
        it.pop("optimized_runs", None)

    data["variant_presets"] = out_presets
    data["items"] = items
    return data


def ensure_pool_file() -> None:
    POOL_PATH.parent.mkdir(parents=True, exist_ok=True)
    if not POOL_PATH.exists():
        save_pool({"variant_presets": [], "items": []})


def load_pool() -> dict[str, Any]:
    """Laedt Pool inkl. Migration; Rueckgabe hat ``variant_presets`` und ``items``."""
    ensure_pool_file()
    with open(POOL_PATH, encoding="utf-8") as f:
        raw = json.load(f)
    if isinstance(raw, list):
        data: dict[str, Any] = {"variant_presets": [], "items": raw}
    elif isinstance(raw, dict):
        data = dict(raw)
    else:
        data = {"variant_presets": [], "items": []}
    data.setdefault("variant_presets", [])
    data.setdefault("items", [])
    data["items"] = [migrate_item(dict(x)) for x in data["items"] if isinstance(x, dict)]
    data = migrate_file_v2(data)
    for it in data["items"]:
        if isinstance(it, dict):
            it.pop("optimized_runs", None)
            normalize_item_generation_metrics(it)
    for p in data.get("variant_presets") or []:
        if isinstance(p, dict):
            p.setdefault("description", "")
    return data


def save_pool(pool: dict[str, Any]) -> None:
    ensure_pool_file()
    vp = pool.get("variant_presets")
    it = pool.get("items")
    if not isinstance(vp, list):
        vp = []
    if not isinstance(it, list):
        it = []
    out = {"variant_presets": vp, "items": it}
    with open(POOL_PATH, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)


def clear_all_generated_answers(pool: dict[str, Any]) -> None:
    """Setzt alle Antworttexte und Generierungsmetriken zurueck (Pure, Standard, Varianten).

    Fragen, IDs, globale ``variant_presets`` sowie Bewertungen und Notizen bleiben erhalten.
    """
    items = pool.get("items")
    if not isinstance(items, list):
        return
    for it in items:
        if not isinstance(it, dict):
            continue
        it["answer_pure"] = None
        it["answer_standard"] = None
        it["latency_ms_pure"] = None
        it["latency_ms_standard"] = None
        it["tokens_in_pure"] = None
        it["tokens_out_pure"] = None
        it["cost_usd_est_pure"] = None
        it["model_pure"] = None
        it["tokens_in_standard"] = None
        it["tokens_out_standard"] = None
        it["cost_usd_est_standard"] = None
        it["model_standard"] = None
        va = it.get("variant_answers")
        if not isinstance(va, dict):
            continue
        for blk in va.values():
            if not isinstance(blk, dict):
                continue
            blk["answer"] = None
            blk["latency_ms"] = None
            blk["tokens_in"] = None
            blk["tokens_out"] = None
            blk["cost_usd_est"] = None
            blk["model"] = None


def load_items() -> list[dict]:
    """Nur Fragen-Liste (Kompatibilitaet)."""
    return list(load_pool().get("items") or [])


def save_items(items: list[dict]) -> None:
    """Speichert nur Items; ``variant_presets`` bleiben aus der Datei erhalten."""
    ensure_pool_file()
    presets: list[Any] = []
    try:
        with open(POOL_PATH, encoding="utf-8") as f:
            cur = json.load(f)
        p = cur.get("variant_presets")
        if isinstance(p, list):
            presets = p
    except (OSError, json.JSONDecodeError):
        pass
    save_pool({"variant_presets": presets, "items": items})


def migrate_item(item: dict) -> dict:
    """Bringt ein Item auf das aktuelle Schema (inkl. Legacy answer_optimized)."""
    if not isinstance(item, dict):
        return item
    item.setdefault("rating_pure", None)
    item.setdefault("rating_standard", None)
    item.setdefault("note_pure", "")
    item.setdefault("note_standard", "")
    item.setdefault("variant_answers", {})

    runs = item.get("optimized_runs")
    if not isinstance(runs, list):
        runs = []

    legacy = item.get("answer_optimized")
    if legacy and str(legacy).strip() and len(runs) == 0 and not item["variant_answers"]:
        runs = [
            {
                "id": str(uuid.uuid4()),
                "label": "Optimiert (importiert)",
                "settings": dict(DEFAULT_SETTINGS_SNAPSHOT),
                "answer": legacy,
                "rating": None,
                "note": "",
            }
        ]
    if runs:
        item["optimized_runs"] = runs
    else:
        item.pop("optimized_runs", None)
    item.pop("answer_optimized", None)
    return item


def new_item(question: str) -> dict:
    q = (question or "").strip()
    return {
        "id": str(uuid.uuid4()),
        "question": q,
        "answer_pure": None,
        "answer_standard": None,
        "latency_ms_pure": None,
        "latency_ms_standard": None,
        "tokens_in_pure": None,
        "tokens_out_pure": None,
        "cost_usd_est_pure": None,
        "model_pure": None,
        "tokens_in_standard": None,
        "tokens_out_standard": None,
        "cost_usd_est_standard": None,
        "model_standard": None,
        "rating_pure": None,
        "rating_standard": None,
        "note_pure": "",
        "note_standard": "",
        "variant_answers": {},
    }


def new_variant_preset(
    name: str,
    settings: OptimizedSettings | dict,
    description: str = "",
) -> dict[str, Any]:
    snap = settings if isinstance(settings, dict) else settings.to_dict()
    return {
        "id": str(uuid.uuid4()),
        "name": (name or "Variante").strip() or "Variante",
        "description": (description or "").strip(),
        "settings": dict(snap),
    }


def variant_answer_block(item: dict, preset_id: str) -> dict[str, Any]:
    """Liefert den Antwort-/Bewertungs-Block fuer eine Preset-ID (legt an falls fehlt)."""
    item.setdefault("variant_answers", {})
    va = item["variant_answers"]
    if preset_id not in va or not isinstance(va[preset_id], dict):
        va[preset_id] = {
            "answer": None,
            "rating": None,
            "note": "",
            "latency_ms": None,
            "tokens_in": None,
            "tokens_out": None,
            "cost_usd_est": None,
            "model": None,
        }
    return va[preset_id]


def fill_missing_answers(
    item: dict,
    embedding_id: str,
    shared: Any,
    model: str,
    presets: list[dict],
    *extra_pos: Any,
    only_variant_preset_id: str | None = None,
    only_optimized_run_id: str | None = None,
    run_one_fn: Any | None = None,
) -> dict:
    """Fuellt nur leere Antwort-Slots; vorhandene Texte bleiben unveraendert.

    Pro neu generierter Antwort werden gespeichert: Gesamt-Latenz (ms),
    Token-Summen (in/out), geschaetzte Kosten (USD) und verwendetes LLM-Modell.

    ``presets``: globale Liste ``variant_presets`` mit ``id``, ``name``, ``description``, ``settings``.

    ``only_variant_preset_id`` / Legacy ``only_optimized_run_id``: nur diese Optimiert-Spalte.

    ``run_one_fn``: optional; Standard ist ``eval.runner.run_one`` (lazy import).
    """
    from .eval.runner import build_pipelines

    if extra_pos:
        if len(extra_pos) != 1:
            raise TypeError(
                "fill_missing_answers: nach (item, embedding_id, shared, model, presets) "
                "hoechstens ein optionales Argument (run_one_fn) erlaubt."
            )
        if run_one_fn is not None:
            raise TypeError("run_one_fn doppelt uebergeben (positional und Keyword).")
        run_one_fn = extra_pos[0]

    if run_one_fn is None:
        from .eval.runner import run_one as run_one_fn

    only_pid = only_variant_preset_id if only_variant_preset_id is not None else only_optimized_run_id

    q = item.get("question", "").strip()
    if not q:
        return item

    if only_pid is not None:
        preset = next((p for p in presets if isinstance(p, dict) and p.get("id") == only_pid), None)
        if not preset:
            return item
        blk = variant_answer_block(item, only_pid)
        if not _is_empty(blk.get("answer")):
            return item
        try:
            opt = _optimized_settings_from_dict(preset.get("settings"))
        except TypeError:
            opt = OptimizedSettings()
        pipes = build_pipelines(embedding_id, opt_settings=opt, shared=shared)
        ea = run_one_fn(pipes["optimized"], q, model)
        _apply_generation_variant_block(blk, ea, model)
        return item

    if _is_empty(item.get("answer_pure")):
        pipes = build_pipelines(embedding_id, opt_settings=OptimizedSettings(), shared=shared)
        ea = run_one_fn(pipes["pure"], q, model)
        _apply_generation_pure(item, ea, model)

    if _is_empty(item.get("answer_standard")):
        pipes = build_pipelines(embedding_id, opt_settings=OptimizedSettings(), shared=shared)
        ea = run_one_fn(pipes["standard"], q, model)
        _apply_generation_standard(item, ea, model)

    for preset in presets:
        if not isinstance(preset, dict):
            continue
        pid = preset.get("id")
        if not pid:
            continue
        blk = variant_answer_block(item, str(pid))
        if not _is_empty(blk.get("answer")):
            continue
        try:
            opt = _optimized_settings_from_dict(preset.get("settings"))
        except TypeError:
            opt = OptimizedSettings()
        pipes = build_pipelines(embedding_id, opt_settings=opt, shared=shared)
        ea = run_one_fn(pipes["optimized"], q, model)
        _apply_generation_variant_block(blk, ea, model)

    return item


def new_optimized_run(label: str, settings: OptimizedSettings | dict) -> dict:
    """Legacy-Hilfe: liefert eine Zeile wie frueher ``optimized_runs`` (Migration)."""
    snap = settings if isinstance(settings, dict) else settings.to_dict()
    return {
        "id": str(uuid.uuid4()),
        "label": (label or "Variante").strip() or "Variante",
        "settings": dict(snap),
        "answer": None,
        "rating": None,
        "note": "",
    }
