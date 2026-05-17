"""10 schwere Testfragen in den Pool einfügen (nur fehlende)."""
from __future__ import annotations

from src.testfragen_pool import load_pool, new_item, save_pool, variant_answer_block

QUESTIONS = [
    "Welche Module sind laut Modulhandbuch in den letzten zwei Semestern des Studiengangs vorgesehen (mit Modulkuerzeln)?",
    "Welche Module umfasst der Studienverlauf zwischen dem 2. und 4. Semester einschliesslich (alle Semester in diesem Bereich, mit Modulkuerzeln)?",
    "Was ist der Unterschied zwischen dem 5. Semester (Praxissemester) und dem Modul Betriebliche Praxis (AI-23) im 6. Semester – welche Rolle hat jeweils Betriebliche Organisation?",
    "Welche Mathematik-Module muss ich laut Studienverlauf vor dem Praxissemester abgeschlossen haben, und welches Mathematik-Modul liegt danach noch im regulären Verlauf?",
    "Wie viele ECTS bringen alle Module aus den Semestern 2, 3 und 4 zusammen laut Moduluebersicht (jeweils pro Semester und als Summe)?",
    "Welche Module im 7. Semester sind Pflicht fuer alle, und welche haengen von der Wahl zweier Vertiefungsrichtungen ab?",
    "Nenne alle Module mit Bezug zu Embedded Systems ueber mehrere Semester hinweg (Grund-/Hauptstudium und Vertiefung) inkl. Semester und ECTS.",
    "Welche Module aus Semester 6 und 7 haben kein Modulkuerzel im Format AI-XX oder weichen von 5 ECTS ab – liste sie mit den tatsaechlichen ECTS.",
    "Ein Studierender hat die Vertiefungen Kommunikation und Verteilte Systeme sowie Kuenstliche Intelligenz gewaehlt: Welche uebrigen Vertiefungsmodule aus dem 7. Semester belegt er laut Regelwerk nicht, und welche Pflichtmodule im 7. Semester bleiben trotzdem?",
    "Welche Module im 3. Semester haben laut Modulhandbuch Vorkenntnisse, die in Semestern 1 oder 2 liegen – nenne Modul, Voraussetzung und Semester der Voraussetzung?",
]


def main() -> None:
    pool = load_pool()
    existing = {(it.get("question") or "").strip() for it in pool.get("items") or [] if isinstance(it, dict)}
    pids = [
        str(p["id"])
        for p in pool.get("variant_presets") or []
        if isinstance(p, dict) and p.get("id")
    ]
    added = 0
    for q in QUESTIONS:
        if q.strip() in existing:
            continue
        it = new_item(q)
        for pid in pids:
            variant_answer_block(it, pid)
        pool["items"].append(it)
        existing.add(q.strip())
        added += 1
    save_pool(pool)
    print(f"Added {added} new items; pool now has {len(pool['items'])} items")


if __name__ == "__main__":
    main()
