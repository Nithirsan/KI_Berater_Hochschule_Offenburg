"""Aggregation von Bewertungen und Fehlernotizen fuer den Testfragen-Pool.

Zusaetzlich: ``aggregate_pipeline_overview`` liefert pro Pipeline Punktesumme
(0*n0 + 1*n1 + 2*n2 + 3*n3), mittlere Bewertung sowie Mittelwerte/Summen
fuer Generierungsmetriken (Latenz, geschaetzte Kosten, Tokens) — jeweils
nur ueber Eintraege, in denen die jeweilige Metrik gesetzt ist.
"""
from __future__ import annotations

from typing import Any


def _acc_float(acc: dict[str, Any], field: str, v: Any) -> None:
    if isinstance(v, bool) or v is None:
        return
    if isinstance(v, (int, float)):
        acc[f"{field}_sum"] += float(v)
        acc[f"{field}_n"] += 1


def _acc_int(acc: dict[str, Any], field: str, v: Any) -> None:
    if isinstance(v, bool) or v is None:
        return
    if isinstance(v, int):
        acc[f"{field}_sum"] += v
        acc[f"{field}_n"] += 1
    elif isinstance(v, float) and v == int(v):
        acc[f"{field}_sum"] += int(v)
        acc[f"{field}_n"] += 1


def _new_acc() -> dict[str, Any]:
    return {
        "lat_sum": 0.0,
        "lat_n": 0,
        "cost_sum": 0.0,
        "cost_n": 0,
        "tin_sum": 0,
        "tin_n": 0,
        "tout_sum": 0,
        "tout_n": 0,
    }


def _finalize_row(r: dict[str, Any], acc: dict[str, Any]) -> None:
    r["bewertet"] = r[0] + r[1] + r[2] + r[3]
    r["rating_sum"] = r[0] * 0 + r[1] * 1 + r[2] * 2 + r[3] * 3
    bew = r["bewertet"]
    r["rating_mean"] = (r["rating_sum"] / bew) if bew else None
    ln, cn, tin, toutn = acc["lat_n"], acc["cost_n"], acc["tin_n"], acc["tout_n"]
    r["mean_latency_ms"] = (acc["lat_sum"] / ln) if ln else None
    r["mean_cost_usd_est"] = (acc["cost_sum"] / cn) if cn else None
    r["total_cost_usd_est"] = acc["cost_sum"] if cn else None
    r["mean_tokens_in"] = (acc["tin_sum"] / tin) if tin else None
    r["mean_tokens_out"] = (acc["tout_sum"] / toutn) if toutn else None


def aggregate_pipeline_overview(
    variant_presets: list[dict],
    items: list[dict],
) -> list[dict[str, Any]]:
    """Eine Zeile pro Pipeline: Zaehlungen 0–3, Punktesumme, Mittelwerte, Generierungsmetriken."""
    if not items:
        return []

    rows: dict[str, dict[str, Any]] = {
        "pure": {"key": "pure", "label": "Pure LLM", "subtitle": "", 0: 0, 1: 0, 2: 0, 3: 0},
        "standard": {"key": "standard", "label": "Standard RAG", "subtitle": "", 0: 0, 1: 0, 2: 0, 3: 0},
    }
    acc_map: dict[str, dict[str, Any]] = {"pure": _new_acc(), "standard": _new_acc()}

    for p in variant_presets or []:
        if not isinstance(p, dict):
            continue
        pid = p.get("id")
        if not pid:
            continue
        key = f"opt:{pid}"
        rows[key] = {
            "key": key,
            "label": f"Optimiert: {p.get('name') or 'Variante'}",
            "subtitle": str(pid)[:8],
            0: 0,
            1: 0,
            2: 0,
            3: 0,
        }
        acc_map[key] = _new_acc()

    for it in items:
        if not isinstance(it, dict):
            continue
        rp = it.get("rating_pure")
        if isinstance(rp, int) and rp in (0, 1, 2, 3):
            rows["pure"][rp] += 1
        rs = it.get("rating_standard")
        if isinstance(rs, int) and rs in (0, 1, 2, 3):
            rows["standard"][rs] += 1

        a_p = acc_map["pure"]
        _acc_float(a_p, "lat", it.get("latency_ms_pure"))
        _acc_float(a_p, "cost", it.get("cost_usd_est_pure"))
        _acc_int(a_p, "tin", it.get("tokens_in_pure"))
        _acc_int(a_p, "tout", it.get("tokens_out_pure"))

        a_s = acc_map["standard"]
        _acc_float(a_s, "lat", it.get("latency_ms_standard"))
        _acc_float(a_s, "cost", it.get("cost_usd_est_standard"))
        _acc_int(a_s, "tin", it.get("tokens_in_standard"))
        _acc_int(a_s, "tout", it.get("tokens_out_standard"))

        va = it.get("variant_answers") or {}
        if not isinstance(va, dict):
            continue
        for pid, blk in va.items():
            if not isinstance(blk, dict):
                continue
            key = f"opt:{pid}"
            if key not in rows:
                rows[key] = {
                    "key": key,
                    "label": f"Optimiert ({str(pid)[:8]})",
                    "subtitle": str(pid)[:8],
                    0: 0,
                    1: 0,
                    2: 0,
                    3: 0,
                }
                acc_map[key] = _new_acc()
            rr = blk.get("rating")
            if isinstance(rr, int) and rr in (0, 1, 2, 3):
                rows[key][rr] += 1
            a_o = acc_map[key]
            _acc_float(a_o, "lat", blk.get("latency_ms"))
            _acc_float(a_o, "cost", blk.get("cost_usd_est"))
            _acc_int(a_o, "tin", blk.get("tokens_in"))
            _acc_int(a_o, "tout", blk.get("tokens_out"))

    out = [rows["pure"], rows["standard"]]
    preset_ids = [str(p.get("id")) for p in (variant_presets or []) if isinstance(p, dict) and p.get("id")]
    for pid in preset_ids:
        k = f"opt:{pid}"
        if k in rows:
            out.append(rows[k])
    extra = sorted([k for k in rows if k.startswith("opt:") and k not in {f"opt:{x}" for x in preset_ids}])
    for k in extra:
        out.append(rows[k])
    for r in out:
        key = str(r["key"])
        _finalize_row(r, acc_map[key])
    return out


def aggregate_rating_rows(
    variant_presets: list[dict],
    items: list[dict],
) -> list[dict[str, Any]]:
    """Rueckwaertskompatibel: gleiche Daten wie ``aggregate_pipeline_overview``."""
    return aggregate_pipeline_overview(variant_presets, items)


def collect_notes_by_pipeline(
    _variant_presets: list[dict],
    items: list[dict],
) -> dict[str, list[dict[str, str]]]:
    """Pro Pipeline-Key eine Liste {question, note, rating}."""
    out: dict[str, list[dict[str, str]]] = {}

    def add_note(key: str, question: str, note: str, rating: str) -> None:
        note = (note or "").strip()
        if not note:
            return
        out.setdefault(key, []).append(
            {"question": question, "note": note, "rating": rating}
        )

    for it in items:
        if not isinstance(it, dict):
            continue
        qtext = (it.get("question") or "")[:500]
        add_note("pure", qtext, it.get("note_pure") or "", str(it.get("rating_pure")))
        add_note("standard", qtext, it.get("note_standard") or "", str(it.get("rating_standard")))
        va = it.get("variant_answers") or {}
        if not isinstance(va, dict):
            continue
        for pid, blk in va.items():
            if not isinstance(blk, dict):
                continue
            key = f"opt:{pid}"
            add_note(key, qtext, blk.get("note") or "", str(blk.get("rating")))

    return out


def pipeline_label_map(variant_presets: list[dict], items: list[dict]) -> dict[str, str]:
    """key -> Anzeigename fuer Notiz-Sektion."""
    m: dict[str, str] = {"pure": "Pure LLM", "standard": "Standard RAG"}
    for p in variant_presets or []:
        if not isinstance(p, dict):
            continue
        pid = p.get("id")
        if pid:
            m[f"opt:{pid}"] = f"Optimiert: {p.get('name') or 'Variante'}"
    for it in items or []:
        if not isinstance(it, dict):
            continue
        va = it.get("variant_answers") or {}
        if not isinstance(va, dict):
            continue
        for pid in va:
            k = f"opt:{pid}"
            if k not in m:
                m[k] = f"Optimiert ({str(pid)[:8]})"
    return m
