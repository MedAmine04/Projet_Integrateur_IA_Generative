"""Recherche dans l'index : texte, tableaux, figures (texte → image) et photo (image → figures)."""
from __future__ import annotations

from pathlib import Path
from typing import Callable

from .colab_client import ComputeClient, ServiceUnavailable, VisionClient
from .store import Hit, VectorStore

RRF_K = 60


def rrf(rankings: list[list[Hit]], k: int = RRF_K) -> list[Hit]:
    """Fusion de classements (Reciprocal Rank Fusion) : un résultat bien classé par plusieurs canaux remonte."""
    score: dict[str, float] = {}
    best: dict[str, Hit] = {}
    for ranking in rankings:
        for rank, h in enumerate(ranking):
            score[h.id] = score.get(h.id, 0.0) + 1.0 / (k + rank + 1)
            if h.id not in best or h.score > best[h.id].score:
                best[h.id] = h
    return [best[i] for i in sorted(score, key=score.get, reverse=True)]


class Retriever:
    """`scope()` retourne les documents où chercher (liste d'identifiants) ou None pour tout l'index."""

    def __init__(self, compute: ComputeClient, store: VectorStore, vision: VisionClient | None = None,
                 scope: Callable[[], list[str] | None] = lambda: None):
        self.compute, self.store, self.vision, self.scope = compute, store, vision, scope

    def passages(self, query: str, k: int = 5) -> list[Hit]:
        vec = self.compute.embed_texts([query])[0]
        return self.store.query_text(vec, k, self.scope(), ["texte"])

    def tables(self, query: str, k: int = 3) -> list[Hit]:
        vec = self.compute.embed_texts([query])[0]
        return self.store.query_text(vec, k, self.scope(), ["tableau"])

    def figures(self, query: str, k: int = 4) -> list[Hit]:
        """Deux canaux fusionnés : CLIP (la requête est comparée aux images) et BGE-M3 (comparée aux descriptions des images)."""
        doc_ids = self.scope()
        by_image = self.store.query_images(self.compute.clip_texts([query])[0], k * 2, doc_ids)
        by_description = self.store.query_text(self.compute.embed_texts([query])[0], k * 2, doc_ids, ["figure"])
        return rrf([by_image, by_description])[:k]

    def by_photo(self, image: str | Path, k: int = 4) -> list[Hit]:
        """Figures de la documentation visuellement proches d'une photo (CLIP image → image)."""
        return self.store.query_images(self.compute.clip_image(image), k, self.scope())

    def describe_photo(self, image: str | Path, question: str = "") -> str:
        if self.vision is None:
            raise ServiceUnavailable("Analyse d'image indisponible.")
        return self.vision.describe_image(image, question)
