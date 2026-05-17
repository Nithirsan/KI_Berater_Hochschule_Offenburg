"""Ingest-Logik für beide Modulhandbuch-Datensätze.

Standard-RAG (``Modulhandbuch_/``)
    Grobe Semester-Dateien + 3 Metadaten-Dateien.
    Wir chunken token-basiert (~500 Tokens, 64 Overlap), splitten
    nach Möglichkeit an ``####``- bzw. ``###``-Abschnittsgrenzen.
    Alle Chunks erhalten ``facet = "all"``.

Optimiertes RAG (``RAG_OPTIMIERT_Modulhandbuch_/``)
    Fein-granulare Struktur. Facette pro Wurzelordner:
        0_Metadaten/  -> facet "metadaten"
        1_Allgemein/  -> facet "allgemein"
        2_Module/     -> facet "modul"
    Modul-Dateien tragen zusätzlich Metadaten (Semester, Modulcode, Name)
    aus dem YAML-Frontmatter, die das Query-Aware Re-Weighting nutzt.
"""
from __future__ import annotations

import re
from dataclasses import asdict
from pathlib import Path

import tiktoken

from .config import PATHS
from .vectorstore import Document


# Token-Encoder einmalig laden (cl100k_base passt für die OpenAI-Modelle 4o*).
_ENCODER = tiktoken.get_encoding("cl100k_base")


# --------------------------------------------------------------------- chunking


def _token_chunks(text: str, max_tokens: int = 500, overlap: int = 64) -> list[str]:
    """Splittet *text* in Stücke von höchstens *max_tokens* Tokens.

    Splitten bevorzugt an Doppel-Newlines und Abschnitts-Headings, fällt
    auf Token-basierten Hard-Cut zurück, wenn ein Block zu lang ist.
    """
    text = text.strip()
    if not text:
        return []

    # Erst grob auf Doppel-Newlines splitten.
    paragraphs = re.split(r"\n{2,}", text)
    chunks: list[str] = []
    buf: list[str] = []
    buf_tokens = 0

    def flush() -> None:
        nonlocal buf, buf_tokens
        if buf:
            chunks.append("\n\n".join(buf).strip())
            buf = []
            buf_tokens = 0

    for para in paragraphs:
        para_tokens = len(_ENCODER.encode(para))
        if para_tokens > max_tokens:
            flush()
            tokens = _ENCODER.encode(para)
            for i in range(0, len(tokens), max_tokens - overlap):
                slice_tokens = tokens[i : i + max_tokens]
                chunks.append(_ENCODER.decode(slice_tokens))
            continue
        if buf_tokens + para_tokens > max_tokens:
            flush()
        buf.append(para)
        buf_tokens += para_tokens
    flush()

    # Overlap zwischen den Chunks (letzte ``overlap`` Tokens des Vorgängers
    # vorne anhängen) für besseren Kontextbezug.
    if overlap > 0 and len(chunks) > 1:
        with_overlap: list[str] = [chunks[0]]
        for prev, cur in zip(chunks, chunks[1:]):
            prev_tokens = _ENCODER.encode(prev)
            tail = _ENCODER.decode(prev_tokens[-overlap:])
            with_overlap.append(f"{tail}\n\n{cur}")
        chunks = with_overlap

    return [c.strip() for c in chunks if c.strip()]


# --------------------------------------------------------------------- frontmatter


_FRONTMATTER_RE = re.compile(r"^---\s*\n(.*?)\n---\s*\n", re.DOTALL)


def _parse_frontmatter(text: str) -> tuple[dict, str]:
    """Parst minimales YAML-Frontmatter (``key: value``-Zeilen)."""
    m = _FRONTMATTER_RE.match(text)
    if not m:
        return {}, text
    raw = m.group(1)
    body = text[m.end() :]
    meta: dict = {}
    for line in raw.splitlines():
        if ":" not in line:
            continue
        key, _, value = line.partition(":")
        meta[key.strip()] = value.strip()
    return meta, body


# --------------------------------------------------------------------- standard


def load_standard_docs() -> list[Document]:
    """Liest ``Modulhandbuch_/`` und chunked grob."""
    root = PATHS.data_std
    if not root.exists():
        raise FileNotFoundError(f"Standard-Datenordner nicht gefunden: {root}")
    docs: list[Document] = []
    for path in sorted(root.glob("*.txt")):
        text = path.read_text(encoding="utf-8", errors="ignore")
        rel = str(path.relative_to(root))
        for i, chunk in enumerate(_token_chunks(text)):
            docs.append(
                Document(
                    id=f"std::{rel}::{i}",
                    text=chunk,
                    source=rel,
                    facet="all",
                    metadata={"chunk_index": i, "filename": path.name},
                )
            )
    return docs


# --------------------------------------------------------------------- optimized


_FACET_BY_FOLDER = {
    "0_Metadaten": "metadaten",
    "1_Allgemein": "allgemein",
    "2_Module": "modul",
}


def _semester_from_path(rel_path: Path) -> str | None:
    for part in rel_path.parts:
        m = re.match(r"Semester(\d+)", part)
        if m:
            return m.group(1)
    return None


def _module_code_from_filename(name: str) -> str | None:
    m = re.match(r"(AI-\d+)_", name)
    return m.group(1) if m else None


def load_optimized_docs() -> list[Document]:
    """Liest ``RAG_OPTIMIERT_Modulhandbuch_/`` mit Facetten + Modul-Metadaten."""
    root = PATHS.data_opt
    if not root.exists():
        raise FileNotFoundError(f"Optimiert-Datenordner nicht gefunden: {root}")

    docs: list[Document] = []
    for path in sorted(root.rglob("*.txt")):
        rel = path.relative_to(root)
        top = rel.parts[0] if rel.parts else ""
        # Wurzeldateien (z.B. Moduluebersicht.txt) als 'metadaten' einsortieren,
        # damit sie beim Multi-Facet-Retrieval erreichbar sind.
        if top == path.name:
            facet = "metadaten"
        else:
            facet = _FACET_BY_FOLDER.get(top, "metadaten")
        text = path.read_text(encoding="utf-8", errors="ignore")
        frontmatter, body = _parse_frontmatter(text)

        meta: dict = {
            "filename": path.name,
            "folder": top,
        }
        if frontmatter:
            meta.update(frontmatter)
        sem = _semester_from_path(rel)
        if sem:
            meta.setdefault("semester", sem)
        mc = _module_code_from_filename(path.name)
        if mc:
            meta.setdefault("modul_id", mc)

        # Falls der Chunk klein genug ist, als ganzes belassen
        # (häufiger Fall im optimierten Datensatz).
        full_text = body if frontmatter else text
        if len(_ENCODER.encode(full_text)) <= 700:
            docs.append(
                Document(
                    id=f"opt::{rel}::0",
                    text=full_text.strip(),
                    source=str(rel),
                    facet=facet,
                    metadata={**meta, "chunk_index": 0},
                )
            )
        else:
            for i, chunk in enumerate(_token_chunks(full_text, max_tokens=600, overlap=80)):
                # Bei jedem Chunk den Modul-Header voranstellen, damit auch der
                # zweite Chunk ohne Frontmatter eindeutig zuordenbar bleibt.
                header_lines = []
                if frontmatter.get("modul_id") and frontmatter.get("modul_name"):
                    header_lines.append(
                        f"[{frontmatter['modul_id']}] {frontmatter['modul_name']}"
                    )
                header = "\n".join(header_lines)
                content = f"{header}\n\n{chunk}".strip() if header else chunk
                docs.append(
                    Document(
                        id=f"opt::{rel}::{i}",
                        text=content,
                        source=str(rel),
                        facet=facet,
                        metadata={**meta, "chunk_index": i},
                    )
                )
    return docs


# --------------------------------------------------------------------- helper


def doc_summary(docs: list[Document]) -> dict:
    """Kleine Übersicht für den Build-Log."""
    facets: dict[str, int] = {}
    for d in docs:
        facets[d.facet] = facets.get(d.facet, 0) + 1
    return {"total": len(docs), "by_facet": facets}


if __name__ == "__main__":
    # CLI-Hilfe: Schnellcheck der Ingest-Funktionen.
    std = load_standard_docs()
    opt = load_optimized_docs()
    print("Standard:", doc_summary(std))
    print("Optimiert:", doc_summary(opt))
    print("Beispiel optimiert (Modul):")
    for d in opt:
        if d.facet == "modul":
            print(asdict(d))
            break
