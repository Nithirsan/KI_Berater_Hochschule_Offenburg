# RAG-Berater HSO

Vergleichende Demo zur Bachelorarbeit **„Optimierung von RAG-Systemen für LLMs"** (Nithirsan Navarathinam, Hochschule Offenburg, 2026).

Drei Chat-Fenster nebeneinander, **eine gemeinsame Eingabe**, identisches LLM in allen drei – nur die Retrieval-/Prompting-Stufe unterscheidet sich:

1. **Pure LLM** – Antwort allein aus parametrischem Wissen, kein Retrieval.
2. **Standard RAG** – klassisches Retrieve-and-Read auf groben Semester-Chunks (Baseline gemäß Fan et al. 2024).
3. **Optimiertes RAG** – fein-granulare Facetten + Multi-Facet-Retrieval, Cross-Encoder Re-Ranking, iteratives CoT-Retrieval, strukturiertes Prompting, Query-Aware Re-Weighting. **Jede Optimierung einzeln zuschaltbar** über das Settings-Icon der Spalte.

Wissensbasis: das offizielle Modulhandbuch des Studiengangs Angewandte Informatik (Bachelor) der Hochschule Offenburg, in zwei Aufbereitungsstufen.

## Vergleichsdesign (Abgleich mit der Hausarbeit)

- **Spalte 2 (Standard RAG)** nutzt immer den **grob gechunkten** Korpus (`standard`-Index).
- **Spalte 3 (Optimiertes RAG)** nutzt immer den **fein/facettierten** Korpus (`optimiert`-Index). Es gibt kein gemeinsames Umschalten des Datensatzes mehr; Top-K, Zitatpflicht und Score-Schwelle bleiben für beide Spalten gemeinsam einstellbar.
- Im Settings-Modal der Spalte 3: Button **„Paper-Preset laden“** – entspricht der Literatur-Story [3][5][6] plus Re-Ranking, ohne Query-Rewriting/HyDE.
- **Testfragen-Pool:** Sidebar → **„Testfragen“** (`pages/3_Testfragen.py`): JSON `data/testfragen_pool.json` mit Tabs **Fragen** und **Auswertung**. Pro Frage: Pure + Standard + **beliebig viele Optimiert-Varianten** (je eigener Snapshot der `OptimizedSettings` beim Anlegen); Antworten gezielt oder gesammelt generieren; Bewertung 0–3 und Fehler-Notiz pro Antwort; CSV-Export **Langform** (eine Zeile pro Frage × Pipeline/Variante mit Antwort, Rating, Notiz). Statistik: Zähler je Pipeline/Variante und gesammelte Notizen.

## Setup

```powershell
# 1) Virtuelles Environment anlegen
python -m venv .venv
.venv\Scripts\activate

# 2) Abhängigkeiten installieren
pip install -r requirements.txt

# 3) Konfiguration
copy .env.example .env
#  .env in einem Editor öffnen und mindestens OPENAI_API_KEY eintragen.
#  Die Pfade DATA_STD_PATH / DATA_OPT_PATH stehen schon korrekt.

# 4) (Optional) Smoke-Test der Daten-Ingest-Logik (erfordert keinen API-Key)
python -m src.ingest

# 5) App starten
streamlit run app.py
```

Beim ersten Start werden zwei FAISS-Indizes gebaut (Standard + Optimiert) und in `indices/` gecached. Beim Wechsel des Embedding-Modells in der GUI wird ein separater Cache-Ordner angelegt – der erste Lauf eines neuen Modells dauert daher länger.

## Bedienung

- Oben den **Modell-** und **Embedding-Selector** verwenden (gilt für alle 3 Chats gleich).
- Unten Frage in das **globale Eingabefeld** eintippen → wird an alle 3 Chats verteilt.
- Pro Chat-Spalte:
  - `🔍 Debug` – zeigt Latenz, Tokens, Kosten, retrievede Quellen, ggf. Facette + CoT-Schritte.
  - `⚙️ Settings` (nur Spalte 3) – Toggles für jede Optimierung + Slider für Top-k, Top-n und CoT-Schritte.
  - `♻️ Reset` – leert den Verlauf dieser Spalte.

## Auto-Evaluation

```powershell
# Alle 30 Golden-Set-Fragen durch alle 3 Pipelines + RAGAs
python -m src.eval.auto_eval

# Nur Effizienz-Metriken (ohne RAGAs)
python -m src.eval.auto_eval --skip-ragas

# Schneller Smoke-Test (5 Fragen)
python -m src.eval.auto_eval --limit 5 --skip-ragas
```

Ergebnisse:
- `results/eval_<timestamp>.csv` – Zeile pro (Frage × Pipeline) mit Antwort, retrievede Quellen, Latenz, Tokens, Kosten.
- `results/eval_<timestamp>_summary.json` – aggregierte Effizienz- und (optional) RAGAs-Metriken.

## Eval-Tab in der UI

Im Streamlit-Sidebar links auf **Evaluation** klicken. Dort:

- Golden-Set per Slider auf gewünschte Anzahl reduzieren.
- Eval-Lauf starten (mit oder ohne RAGAs).
- Antworten der drei Pipelines im 3-Spalten-Vergleich pro Frage.
- Manuelle 1–5-Sterne-Bewertung pro Antwort.
- Export als **CSV / JSON / Markdown** (für Anhang der Bachelorarbeit).

## Projektstruktur

```text
rag-berater/
├── app.py                  Streamlit-Hauptapp (3 Spalten, paralleles Streaming)
├── pages/
│   ├── 2_Evaluation.py     Eval-Tab (Golden-Set)
│   └── 3_Testfragen.py     Testfragen-Pool + CSV-Export
├── data/
│   └── testfragen_pool.json   Persistente Testfragen (versionierbar)
├── assets/logo.png         HS-Offenburg-Logo
├── src/
│   ├── config.py           .env-Loader, Modell-Kataloge, Index-Cache-Helpers
│   ├── llm.py              OpenAI-Streaming-Client + Token/Latenz/Kosten
│   ├── embeddings.py       OpenAI 3-small/3-large + lokal BGE-M3
│   ├── vectorstore.py      FAISS-IndexFlatIP mit Facet-Filter + Persistenz
│   ├── ingest.py           Standard + Optimiert: Chunking + Metadaten
│   ├── testfragen_pool.py  Persistenz, Migration, fill_missing (Multi-Opt)
│   ├── testfragen_stats.py Aggregation Bewertungen/Notizen für Auswertung
│   ├── runner.py           Paralleles Streaming aller 3 Pipelines
│   ├── pipelines/
│   │   ├── base.py         ChatMessage, StreamEvent, PipelineTrace
│   │   ├── pure_llm.py     Pipeline 1
│   │   ├── standard_rag.py Pipeline 2 (Baseline)
│   │   └── optimized_rag.py Pipeline 3 (mit Toggles)
│   ├── retrieval/
│   │   ├── facet_classifier.py  LLM + Heuristik
│   │   ├── query_aware.py       Score-Reweighting
│   │   ├── reranker.py          BGE-Reranker-v2-m3 (Cross-Encoder)
│   │   └── cot_loop.py          Iteratives CoT-Retrieval
│   ├── ui/
│   │   ├── theme.py             HSO-CSS + Header-Banner
│   │   ├── chat_panel.py        Eine Chat-Spalte
│   │   ├── debug_panel.py       Debug-Ansicht
│   │   └── settings_panel.py    Settings-Ansicht (nur Spalte 3)
│   └── eval/
│       ├── golden_set.json      30 Fragen mit Soll-Antwort + Soll-Quellen
│       ├── runner.py            gemeinsame Eval-Laufzeit
│       ├── ragas_eval.py        RAGAs-Metriken (lazy import)
│       └── auto_eval.py         CLI
├── indices/                Cache der FAISS-Indizes (gitignored)
├── results/                Eval-Outputs (gitignored)
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

## Optimierungen im Detail

| Optimierung | Quelle | Was tut sie? |
|-------------|--------|--------------|
| Multi-Facet-Retrieval | [3] | LLM klassifiziert die Anfrage und filtert den Index auf die relevanten Facetten (`metadaten` / `allgemein` / `modul`). |
| Query-Aware Re-Weighting | [4] | Boost-Score für Treffer, deren Modul-ID/Semester zur Anfrage passen (gewichtet die Vektor-Scores nach Intent). |
| Cross-Encoder Re-Ranking | – | `BAAI/bge-reranker-v2-m3` ordnet die Top-k Treffer neu (deutlich präziser als reine Vektor-Suche). |
| Iteratives CoT-Retrieval | [5] | LLM plant nach jedem Reasoning-Schritt eine Folge-Suche, bis die Frage gedeckt ist (max. konfigurierbar). |
| Strukturiertes Prompting | [6] | Prompt-Programming mit Rolle, Schritten und festem Antwort-Schema (Kernaussage / Details / Quellen). |

## Branding

- Logo: `assets/logo.png` (HS Offenburg)
- Farben: Rot `#ff0000`, Blau `#131d6e`, Weiß
- Header und Pipeline-Spalten greifen die Hochschulfarben auf.

## Hinweise

- **Kosten:** Pro Query werden alle 3 Pipelines gefeuert. Mit `gpt-4o-mini` (Default) sind 30 Eval-Fragen typischerweise < 0,10 USD.
- **BGE-M3 / BGE-Reranker** sind lokale Modelle: erster Lauf lädt ca. 2–3 GB Modellgewichte herunter. Wird Re-Ranking deaktiviert oder OpenAI-Embeddings gewählt, fällt das weg.
- Wenn das Embedding-Modell gewechselt wird, müssen die FAISS-Indizes einmal neu gebaut werden (oben rechts „🔁 Indizes neu bauen").

## Quellen (siehe Bachelorarbeit)

[1] Fan et al., *A Survey on RAG Meeting LLMs*, KDD '24.
[3] *Enhancing Product Search with Query-Aware Multi-Facet Explanations*, ACM 2026.
[4] *Personalizing Search Results Using Hierarchical RNN with Query-aware Attention*, CIKM 2018.
[5] Trivedi et al., *Interleaving Retrieval with Chain-of-Thought Reasoning*, ACL 2023.
[6] Reynolds & McDonell, *Prompt Programming for Large Language Models*, CHI EA 2021.
[7] Hochschule Offenburg, *Bachelor Angewandte Informatik – Modulhandbuch*, 2024.
