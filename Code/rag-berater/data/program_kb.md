# Programm-Wissen: Bachelor Angewandte Informatik (Hochschule Offenburg)

> Dieses Dokument ist *kuratiertes Strukturwissen* fuer den Query-Rewriter.
> Es wird **nicht** als Quelle in den finalen Antwort-Prompt aufgenommen
> und ersetzt **nicht** das offizielle Modulhandbuch. Es dient nur dazu,
> vage oder relative Anfragen ("letzten 2 Semestern", "kommendes
> Semester", "vor dem Praxissemester") in eindeutige Sub-Queries
> umzuformen.

## Studiengang-Eckdaten

- **Name**: Bachelor Angewandte Informatik
- **Hochschule**: Hochschule Offenburg
- **Regelstudienzeit**: 7 Semester
- **Praxissemester**: Semester 5 (Betriebliche Organisation/Projekt im Unternehmen)
- **Abschluss**: Bachelor of Science (B.Sc.)

## Aufloesung relativer Semester-Bezuege

Wenn der Nutzer kein konkretes Semester nennt:

- **"die letzten X Semester"**  -> Semester (8 - X) ... 7
  Beispiele: letzte 1 = nur Sem 7; letzte 2 = Sem 6 + 7; letzte 3 = Sem 5 + 6 + 7.
- **"die ersten X Semester"**   -> Semester 1 ... X
- **"die mittleren Semester"**  -> Semester 3 + 4
- **"vor dem Praxissemester"**  -> Semester 1 ... 4
- **"nach dem Praxissemester"** -> Semester 6 + 7
- **"das aktuelle Semester" / "dieses Semester" / "kommendes Semester"**
  -> bleibt mehrdeutig; nur dann konkretisieren, wenn aus dem Gespraechsverlauf
     ein Semester ableitbar ist. Sonst Original-Frage beibehalten.

## Modul-Index (Semester -> Module)

Nur als grobes Skelett fuer den Rewriter. Die exakte Quelle ist das Modulhandbuch.

- **Semester 1**: AI-01 Grafische Benutzerschnittstellen, AI-02 Technische Informatik, AI-03 Methodenkompetenz, AI-04 Programmierung 1, AI-05 Mathematik 1
- **Semester 2**: AI-06 Rechnerarchitekturen, AI-07 Betriebssysteme, AI-08 Algorithmen und Datenstrukturen, AI-09 Programmierung 2, AI-10 Mathematik 2
- **Semester 3**: AI-12 Computernetze, AI-13 Datenbanksysteme 1, AI-14 Software Engineering 1, AI-15 Systemprogrammierung, AI-16 Mathematik 3, AI-17 Internet-Programmierung
- **Semester 4**: AI-11 Seminar 1, AI-18 Projektmanagement, AI-19 Datenbanksysteme 2, AI-20 Software Engineering 2, AI-21 Embedded Systems 1, AI-22 Mathematik 4
- **Semester 5**: Betriebliche Organisation (Praxissemester)
- **Semester 6**: AI-23 Betriebliche Praxis, AI-27 Projekt, AI-28 IT-Security, AI-29 Enterprise Anwendungen, Verteilte Systeme, Wahlpflichtfach
- **Semester 7**: Bachelorarbeit, Vertiefungsseminar, Vertiefung Anwendungsentwicklung, Vertiefung Embedded Systems, Vertiefung Kommunikation und Verteilte Systeme, Vertiefung Kuenstliche Intelligenz

## Hinweise zum Rewriting

- Eine Sammelanfrage ueber mehrere Semester immer in **eine Sub-Query pro Semester** zerlegen
  (z.B. "Module im 6. Semester" und "Module im 7. Semester"), nicht in eine kombinierte Suche -
  der Vektor-Index liefert pro Semester deutlich praezisere Treffer.
- Konkrete Modulkuerzel (AI-XX) immer woertlich uebernehmen, niemals raten.
- Bei reinen Faktenfragen ohne relativen Bezug ("Wie viele ECTS hat AI-13?") keine
  Sub-Queries erzeugen - main_query bleibt das Original.
