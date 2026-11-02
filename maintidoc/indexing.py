"""Indexation d'un PDF : extraction → description des figures → embeddings → ChromaDB (reprise et mise à jour sûres)."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Callable

from .colab_client import ComputeClient, ServiceUnavailable, VisionClient
from .config import DESCRIPTIONS_CACHE, EXTRACT_DIR
from .extraction import Extraction, extract_pdf, file_id
from .store import VectorStore

Progress = Callable[[float, str], None]


class DescriptionCache:
    """Descriptions des images mémorisées par empreinte du fichier : relancer l'indexation ne refait pas les appels coûteux."""

    def __init__(self, path: Path = DESCRIPTIONS_CACHE):
        self.path = Path(path)
        self.data = json.loads(self.path.read_text(encoding="utf-8")) if self.path.is_file() else {}

    @staticmethod
    def key(image: Path) -> str:
        return hashlib.sha256(Path(image).read_bytes()).hexdigest()

    def get(self, image: Path) -> str | None:
        return self.data.get(self.key(image))

    def put(self, image: Path, text: str) -> None:
        self.data[self.key(image)] = text
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.data, ensure_ascii=False, indent=1), encoding="utf-8")
        os.replace(tmp, self.path)


def fallback_description(caption: str, page: int, origin: str) -> str:
    kind = "Page de la documentation contenant un schéma" if origin == "page" else "Image de la documentation"
    return f"{kind} (page {page})." + (f" {caption}" if caption else "")


def describe_figures(ext: Extraction, vision: VisionClient | None, cache: DescriptionCache, progress: Progress,
                     lo: float, hi: float) -> tuple[list[str], int]:
    """Retourne (descriptions, nombre d'échecs). Une image non décrite garde une description de repli : l'indexation continue."""
    out, failures = [], 0
    for i, fig in enumerate(ext.figures):
        progress(lo + (hi - lo) * i / max(len(ext.figures), 1), f"Analyse des figures ({i + 1}/{len(ext.figures)})")
        text = cache.get(fig.path)
        if text is None and vision is not None:
            try:
                text = vision.describe_image(fig.path, fig.caption)
                cache.put(fig.path, text)
            except ServiceUnavailable:
                failures += 1
        if text is None:
            text = fallback_description(fig.caption, fig.page, fig.origin)
        elif fig.caption:
            text = f"{text} Légende du document : {fig.caption}"
        out.append(text)
    return out, failures


def index_pdf(pdf_path: str | Path, compute: ComputeClient, store: VectorStore, vision: VisionClient | None = None, *,
              force: bool = False, render: str = "auto", progress: Progress | None = None,
              extract_dir: Path = EXTRACT_DIR, cache: DescriptionCache | None = None) -> dict:
    """Indexe un PDF. Si le même fichier (même empreinte) est déjà indexé, ne fait rien sauf `force`.
    En cas d'erreur, rien de partiel ne reste dans la base."""
    say = progress or (lambda f, m: None)
    pdf_path = Path(pdf_path)
    doc_id = file_id(pdf_path)
    known = store.documents().get(doc_id)
    if known and not force:
        say(1.0, "Document déjà indexé")
        return {**known, "doc_id": doc_id, "skipped": True}

    for old in store.find_by_name(pdf_path.name) + ([doc_id] if known else []):   # nouvelle version du même fichier
        store.delete_doc(old)
        store.unregister(old)

    cache = cache or DescriptionCache()
    try:
        ext = extract_pdf(pdf_path, extract_dir, render=render, progress=lambda f, m: say(0.25 * f, m))
        descriptions, failures = describe_figures(ext, vision, cache, say, 0.25, 0.65)

        say(0.65, "Indexation du texte")
        t_ids, t_docs, t_metas, t_embed = [], [], [], []
        for p in ext.passages:
            prefix = {"texte": "t", "tableau": "b"}[p.kind]
            t_ids.append(f"{doc_id}:{prefix}:{p.page}:{p.chunk}")
            t_docs.append(p.text)
            t_embed.append(f"{p.section}\n{p.text}" if p.section and p.kind == "texte" else p.text)
            t_metas.append({"doc_id": doc_id, "doc": ext.name, "kind": p.kind, "page": p.page, "chunk": p.chunk,
                            "section": p.section, "caption": p.caption})
        f_ids, f_metas = [], []
        for i, (fig, desc) in enumerate(zip(ext.figures, descriptions)):
            f_ids.append(f"{doc_id}:f:{i}")
            f_metas.append({"doc_id": doc_id, "doc": ext.name, "kind": "figure", "page": fig.page, "chunk": i,
                            "section": fig.section, "caption": fig.caption, "image_path": str(fig.path), "origin": fig.origin})
        vectors = compute.embed_texts(t_embed + descriptions)
        store.add_text(t_ids + f_ids, t_docs + descriptions, t_metas + f_metas, vectors)

        say(0.85, "Indexation des images")
        clip_vecs = []
        for i, fig in enumerate(ext.figures):
            say(0.85 + 0.13 * i / max(len(ext.figures), 1), f"Indexation des images ({i + 1}/{len(ext.figures)})")
            clip_vecs.append(compute.clip_image(fig.path))
        if f_ids:
            store.add_images(f_ids, descriptions, f_metas, clip_vecs)
    except BaseException:
        store.delete_doc(doc_id)
        raise

    info = {"name": ext.name, "path": str(pdf_path), "title": ext.title, **ext.stats(),
            "figures_non_decrites": failures if vision is not None else len(ext.figures)}
    store.register(doc_id, info)
    say(1.0, "Document prêt")
    return {**info, "doc_id": doc_id, "skipped": False}
