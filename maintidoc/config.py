"""Configuration : chemins, paramètres de découpage et connexion au serveur de calcul (fichier .env)."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PDF_DIR = ROOT / "data" / "pdfs"
ARTIFACTS = ROOT / "artifacts"
CHROMA_DIR = ARTIFACTS / "chroma"
EXTRACT_DIR = ARTIFACTS / "extraction"
UPLOAD_DIR = ARTIFACTS / "uploads"
REGISTRY_FILE = ARTIFACTS / "documents.json"
DESCRIPTIONS_CACHE = ARTIFACTS / "descriptions_cache.json"
MAINTENANCE_DB = ARTIFACTS / "maintenance.db"      # base du service de maintenance simulé (historique, tickets, audit)
SECRET_FILE = ARTIFACTS / "secret.key"             # secret de signature des jetons : jamais dans Git, jamais montré au modèle

# Collections ChromaDB : un espace vectoriel par modèle d'embedding (on ne mélange jamais deux espaces)
TEXT_COLLECTION = "text_bge_m3"        # passages, tableaux et descriptions de figures (1024 dimensions)
IMAGE_COLLECTION = "images_clip"       # figures (vecteur d'image CLIP, 512 dimensions)

# Découpage du texte (mots) : BGE-M3 accepte de longs passages, on garde des fragments précis et citables
CHUNK_WORDS = 170
CHUNK_OVERLAP_WORDS = 30
TABLE_MAX_CHARS = 1600
MIN_IMAGE_SIDE = 80            # pixels : en dessous, pictogrammes et filets sont ignorés
LOGO_MAX_PAGES = 3             # une image identique sur plus de pages est un logo / en-tête : ignorée

DEFAULTS = {"OLLAMA_BASE_URL": "http://localhost:11434", "EMBED_BASE_URL": "", "EMBED_API_KEY": "",
            "LLM_MODEL": "qwen2.5:7b", "VLM_MODEL": "qwen2.5vl:7b"}


def load_env(path: Path | None = None) -> None:
    """Lit .env sans écraser les variables déjà définies dans l'environnement."""
    env = path or ROOT / ".env"
    if env.is_file():
        for line in env.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip())


def load_secret() -> str:
    """Secret de signature (variable MAINTIDOC_SECRET, sinon fichier généré une fois dans artifacts/)."""
    load_env()
    env = os.environ.get("MAINTIDOC_SECRET", "").strip()
    if len(env) >= 16:
        return env
    if SECRET_FILE.is_file() and len(SECRET_FILE.read_text().strip()) >= 16:
        return SECRET_FILE.read_text().strip()
    import secrets
    SECRET_FILE.parent.mkdir(parents=True, exist_ok=True)
    SECRET_FILE.write_text(secrets.token_urlsafe(48))
    try:
        SECRET_FILE.chmod(0o600)
    except OSError:
        pass
    return SECRET_FILE.read_text().strip()


@dataclass(frozen=True)
class Settings:
    ollama_url: str
    embed_url: str
    embed_key: str
    llm_model: str
    vlm_model: str

    @classmethod
    def load(cls) -> "Settings":
        load_env()
        g = lambda k: os.environ.get(k, DEFAULTS[k]).strip()  # noqa: E731
        return cls(g("OLLAMA_BASE_URL").rstrip("/"), g("EMBED_BASE_URL").rstrip("/"), g("EMBED_API_KEY"),
                   g("LLM_MODEL"), g("VLM_MODEL"))
