"""Enregistrement sécurisé des fichiers envoyés par l'utilisateur (photos et PDF)."""
from __future__ import annotations

import hashlib
import io
import re
from pathlib import Path

from PIL import Image, UnidentifiedImageError

from .config import PDF_DIR, UPLOAD_DIR
from .imaging import to_rgb

MAX_IMAGE_BYTES = 10 * 1024 * 1024
MAX_PIXELS = 40_000_000
MAX_PDF_BYTES = 200 * 1024 * 1024


class UploadError(ValueError):
    """Fichier refusé (message affichable à l'utilisateur)."""


def save_photo(data: bytes, upload_dir: Path = UPLOAD_DIR) -> str:
    """Contrôle le format réel, la taille et les dimensions, puis RE-ENCODE en JPEG (métadonnées EXIF supprimées)."""
    if len(data) > MAX_IMAGE_BYTES:
        raise UploadError("Photo trop volumineuse (10 Mo maximum).")
    try:
        img = Image.open(io.BytesIO(data))
        if img.format not in ("JPEG", "PNG", "WEBP"):
            raise UploadError("Format non pris en charge : utilisez JPEG, PNG ou WEBP.")
        if img.width * img.height > MAX_PIXELS:
            raise UploadError("Image trop grande.")
        img.load()
        img = to_rgb(img)
    except UploadError:
        raise
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError, SyntaxError):
        raise UploadError("Fichier image invalide.") from None
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=90)
    upload_dir.mkdir(parents=True, exist_ok=True)
    path = upload_dir / f"{hashlib.sha256(buf.getvalue()).hexdigest()[:16]}.jpg"
    if not path.is_file():
        path.write_bytes(buf.getvalue())
    return str(path)


def save_pdf(data: bytes, filename: str, pdf_dir: Path = PDF_DIR) -> Path:
    """Enregistre un PDF dans data/pdfs (en-tête %PDF vérifié, nom assaini : jamais de chemin fourni par l'utilisateur)."""
    if not data.startswith(b"%PDF"):
        raise UploadError("Ce fichier n'est pas un PDF valide.")
    if len(data) > MAX_PDF_BYTES:
        raise UploadError("PDF trop volumineux (200 Mo maximum).")
    stem = re.sub(r"[^\w\- ]+", "_", Path(filename).stem, flags=re.UNICODE).strip(" _")[:80] or "document"
    pdf_dir.mkdir(parents=True, exist_ok=True)
    path = pdf_dir / f"{stem}.pdf"
    path.write_bytes(data)
    return path
