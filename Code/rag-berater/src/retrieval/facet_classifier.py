"""LLM-basierter Facetten-Klassifikator für das optimierte RAG.

Erkennt zusätzlich, falls vorhanden, das gemeinte Semester und einen
Modulcode (Format AI-XX). Diese Hinweise werden vom Query-Aware
Re-Weighting gewichtet (vgl. Gliederung Kap. II.5 [4]).
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

from ..llm import LLMClient, LLMTrace
from ..prompts import FACET_CLASSIFIER_SYSTEM


_VALID_FACETS = {"modul", "allgemein", "metadaten"}
_MODUL_RE = re.compile(r"\bAI[-\s]?(\d{1,2})\b", re.IGNORECASE)
_SEMESTER_RE = re.compile(r"\b(\d)\.?\s*Semester\b|\bSemester\s*(\d)\b", re.IGNORECASE)
# Sammelanfragen ("welche/welches/alle/noch/weitere/andere/liste/uebersicht/...")
# brauchen die metadaten-Facette (Modul-/Semesteruebersichten), sonst werden
# Tabellen wie 2.Studienstruktur_Modulliste.txt vom Filter ausgeschlossen.
_COLLECTION_RE = re.compile(
    r"\b(welche|welches|alle|andere|noch|weitere|sonstige|liste|"
    r"übersicht|uebersicht|modulindex|struktur|gesamt|insgesamt|alle\s*module)\b",
    re.IGNORECASE,
)


@dataclass
class FacetResult:
    facets: list[str] = field(default_factory=list)
    semester: str | None = None
    modul_id: str | None = None
    raw: str = ""


def _heuristic(query: str) -> FacetResult:
    """Schnelle heuristische Vorklassifikation als Backup/Plausibilitätscheck."""
    res = FacetResult()
    q = query.lower()

    m = _MODUL_RE.search(query)
    if m:
        res.modul_id = f"AI-{int(m.group(1)):02d}"

    s = _SEMESTER_RE.search(query)
    if s:
        res.semester = (s.group(1) or s.group(2)) or None

    if any(w in q for w in ["prüf", "klausur", "note", "anmeld", "studienplan", "verlauf", "ects-summe"]):
        res.facets.append("allgemein")
    if res.modul_id or any(w in q for w in [
        "modul ", "vorlesung", "labor", "übung", "lehrform", "modulverantwortlich",
        "dozent", "professor", "ects", "sws", "workload", "literatur"
    ]):
        res.facets.append("modul")
    # Sammelanfragen ziehen IMMER die metadaten-Facette mit ein.
    if _COLLECTION_RE.search(query):
        res.facets.append("metadaten")
    # Wenn ein Semester genannt wird aber kein konkretes Modulkuerzel,
    # ist das praktisch immer eine Sammelanfrage ueber die Module dieses
    # Semesters -> metadaten + modul gemeinsam zulassen.
    if res.semester and not res.modul_id:
        if "metadaten" not in res.facets:
            res.facets.append("metadaten")
        if "modul" not in res.facets:
            res.facets.append("modul")

    if not res.facets:
        # Default: allgemein + modul (am breitesten)
        res.facets = ["allgemein", "modul"]
    # Duplikate entfernen, Reihenfolge erhalten
    seen: set[str] = set()
    res.facets = [f for f in res.facets if not (f in seen or seen.add(f))]
    return res


def _format_history_snippet(history: list | None, max_turns: int = 2) -> str:
    """Letzte ``max_turns`` User-Fragen als kurzen Kontextblock fuer den
    Klassifikator. So koennen implizite Bezuege wie ``noch``, ``weiteres``
    oder ``und sonst`` ueber Turn-Grenzen hinweg aufgeloest werden."""
    if not history:
        return ""
    user_turns = [m for m in history if getattr(m, "role", None) == "user"]
    if not user_turns:
        return ""
    last = user_turns[-max_turns:]
    lines = [f"- {m.content.strip()}" for m in last if m.content]
    if not lines:
        return ""
    return "Vorherige Nutzerfragen (juengste zuletzt):\n" + "\n".join(lines)


def classify(
    query: str,
    llm: LLMClient,
    model: str,
    trace: LLMTrace | None = None,
    history: list | None = None,
) -> FacetResult:
    """Klassifiziert die Anfrage. Fällt bei Fehlern auf die Heuristik zurück.

    ``history`` (optional): Liste von ``ChatMessage``. Die letzten User-Turns
    werden dem Klassifikator als Kontext mitgegeben, damit Folgefragen wie
    "und welches Modul habe ich noch?" korrekt aufgeloest werden.
    """
    heur = _heuristic(query)

    history_block = _format_history_snippet(history)
    user_content = (
        f"{history_block}\n\nAktuelle Frage: {query}" if history_block else query
    )

    messages = [
        {"role": "system", "content": FACET_CLASSIFIER_SYSTEM},
        {"role": "user", "content": user_content},
    ]
    try:
        text, usage = llm.complete(messages=messages, model=model, temperature=0.0, max_tokens=120)
        if trace is not None:
            trace.add(usage)
        # JSON aus Antwort extrahieren (manche Modelle wrappen in ```json).
        json_match = re.search(r"\{.*\}", text, re.DOTALL)
        if not json_match:
            return FacetResult(facets=heur.facets, semester=heur.semester, modul_id=heur.modul_id, raw=text)
        parsed = json.loads(json_match.group(0))
    except Exception as e:  # noqa: BLE001
        return FacetResult(
            facets=heur.facets,
            semester=heur.semester,
            modul_id=heur.modul_id,
            raw=f"<heuristic fallback: {e}>",
        )

    facets = [f for f in parsed.get("facets", []) if f in _VALID_FACETS]
    if not facets:
        facets = heur.facets

    # Heuristik-Sicherheitsnetz: Bei Sammelindikatoren oder "Semester ohne
    # Modul" garantieren wir, dass 'metadaten' enthalten ist - selbst wenn
    # das LLM es vergessen hat.
    semester = str(parsed["semester"]) if parsed.get("semester") else heur.semester
    modul_id = parsed.get("modul_id") or heur.modul_id
    if (semester and not modul_id) or _COLLECTION_RE.search(query):
        if "metadaten" not in facets:
            facets = facets + ["metadaten"]
        if semester and "modul" not in facets:
            facets = facets + ["modul"]

    return FacetResult(
        facets=facets,
        semester=semester,
        modul_id=modul_id,
        raw=text,
    )
