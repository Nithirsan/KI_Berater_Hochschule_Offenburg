"""Zentrale Konfiguration für den RAG-Berater HSO.

Lädt Werte aus .env und exponiert getypte Konstanten/Hilfen.
"""
from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env", override=False)


# ----------------------------- Modell-Kataloge -----------------------------

# LLM-Modelle, die in der GUI auswählbar sind. Kosten/Größenangaben dienen nur
# der Anzeige; die eigentliche Abrechnung erfolgt über OpenAI.
LLM_MODELS: list[dict] = [
    {"id": "gpt-4o-mini", "label": "GPT-4o-mini (schnell, günstig)"},
    {"id": "gpt-4.1-mini", "label": "GPT-4.1-mini (neu, sehr günstig)"},
    {"id": "gpt-4o", "label": "GPT-4o (höchste Qualität)"},
    {"id": "gpt-4.1", "label": "GPT-4.1 (sehr hohe Qualität)"},
]

# Embedding-Modelle. Format: "<provider>:<model>".
# provider in {"openai", "bge"}.
EMBEDDING_MODELS: list[dict] = [
    {
        "id": "openai:text-embedding-3-small",
        "label": "OpenAI 3-small (1536d, günstig)",
        "provider": "openai",
        "model": "text-embedding-3-small",
        "dim": 1536,
    },
    {
        "id": "openai:text-embedding-3-large",
        "label": "OpenAI 3-large (3072d, beste API-Qualität)",
        "provider": "openai",
        "model": "text-embedding-3-large",
        "dim": 3072,
    },
    {
        "id": "bge:BAAI/bge-m3",
        "label": "BGE-M3 lokal (1024d, kostenlos, multilingual)",
        "provider": "bge",
        "model": "BAAI/bge-m3",
        "dim": 1024,
    },
]


def get_embedding_meta(emb_id: str) -> dict:
    """Liefert das Metadaten-Dict zu einer Embedding-ID."""
    for m in EMBEDDING_MODELS:
        if m["id"] == emb_id:
            return m
    raise ValueError(f"Unbekanntes Embedding-Modell: {emb_id}")


# ----------------------------- Pfad-Konfiguration -----------------------------


@dataclass(frozen=True)
class Paths:
    project_root: Path
    data_std: Path
    data_opt: Path
    index_cache: Path
    assets: Path
    results: Path


def _resolve_path(env_value: str | None, fallback: Path) -> Path:
    if env_value:
        return Path(env_value).expanduser().resolve()
    return fallback


PATHS = Paths(
    project_root=PROJECT_ROOT,
    data_std=_resolve_path(
        os.getenv("DATA_STD_PATH"),
        Path("f:/Desktop/Uni/KI/HandsOnSeminar/Code/Abgabe_Code/ki/Data/Modulhandbuch/RAG/Modulhandbuch_"),
    ),
    data_opt=_resolve_path(
        os.getenv("DATA_OPT_PATH"),
        Path("f:/Desktop/Uni/KI/HandsOnSeminar/Code/Abgabe_Code/ki/Data/Modulhandbuch/RAG/RAG_OPTIMIERT_Modulhandbuch_"),
    ),
    index_cache=_resolve_path(
        os.getenv("INDEX_CACHE_DIR"),
        PROJECT_ROOT / "indices",
    ),
    assets=PROJECT_ROOT / "assets",
    results=PROJECT_ROOT / "results",
)

PATHS.index_cache.mkdir(parents=True, exist_ok=True)
PATHS.results.mkdir(parents=True, exist_ok=True)


# ----------------------------- Defaults -----------------------------

DEFAULT_LLM_MODEL = os.getenv("DEFAULT_LLM_MODEL", "gpt-4o-mini")
DEFAULT_EMBEDDING_MODEL = os.getenv("DEFAULT_EMBEDDING_MODEL", "openai:text-embedding-3-small")

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")


# ----------------------------- Index-Cache-Helpers -----------------------------


def index_dir(dataset: str, embedding_id: str) -> Path:
    """Eindeutiger Cache-Ordner pro (Dataset, Embedding-Modell).

    Beispiel: indices/standard__openai_text-embedding-3-small_a1b2c3
    Der kurze Hash schützt vor Sonderzeichen-Kollisionen.
    """
    safe = embedding_id.replace(":", "_").replace("/", "-")
    short = hashlib.md5(embedding_id.encode("utf-8")).hexdigest()[:6]
    folder = PATHS.index_cache / f"{dataset}__{safe}_{short}"
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def has_api_key() -> bool:
    return bool(OPENAI_API_KEY) and OPENAI_API_KEY.startswith("sk-")
