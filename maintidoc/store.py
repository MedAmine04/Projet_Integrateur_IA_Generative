"""Base vectorielle ChromaDB et registre des documents indexés.

Deux collections (un espace vectoriel par modèle d'embedding) :
  - text_bge_m3  : passages de texte, tableaux et descriptions de figures (BGE-M3, 1024 dimensions)
  - images_clip  : figures (vecteur CLIP de l'image, 512 dimensions)
Les fichiers image restent sur le disque ; la base n'en garde que le chemin (métadonnée `image_path`).
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import chromadb

from .config import CHROMA_DIR, IMAGE_COLLECTION, REGISTRY_FILE, TEXT_COLLECTION


@dataclass
class Hit:
    id: str
    kind: str                 # texte | tableau | figure
    score: float              # similarité cosinus (1 = identique)
    doc_id: str
    doc: str                  # nom du fichier PDF
    page: int
    text: str                 # passage, tableau en Markdown, ou description de la figure
    section: str = ""
    image_path: str = ""
    origin: str = ""
    caption: str = ""
    channel: str = ""         # canal de recherche ayant trouvé ce résultat (texte | image)

    def as_dict(self) -> dict:
        return self.__dict__.copy()


def _where(doc_ids: list[str] | None, kinds: list[str] | None) -> dict | None:
    conds = []
    if doc_ids:
        conds.append({"doc_id": {"$in": list(doc_ids)}})
    if kinds:
        conds.append({"kind": {"$in": list(kinds)}})
    return None if not conds else conds[0] if len(conds) == 1 else {"$and": conds}


def _to_hits(res: dict, channel: str) -> list[Hit]:
    hits = []
    for hid, doc, meta, dist in zip(res["ids"][0], res["documents"][0], res["metadatas"][0], res["distances"][0]):
        hits.append(Hit(id=hid, kind=meta["kind"], score=round(1.0 - float(dist), 4), doc_id=meta["doc_id"], doc=meta["doc"],
                        page=int(meta["page"]), text=doc, section=meta.get("section", ""), image_path=meta.get("image_path", ""),
                        origin=meta.get("origin", ""), caption=meta.get("caption", ""), channel=channel))
    return hits


class VectorStore:
    def __init__(self, path: Path = CHROMA_DIR, registry: Path = REGISTRY_FILE):
        Path(path).mkdir(parents=True, exist_ok=True)
        self.client = chromadb.PersistentClient(path=str(path))
        cosine = {"hnsw:space": "cosine"}
        self.text = self.client.get_or_create_collection(TEXT_COLLECTION, metadata=cosine)
        self.images = self.client.get_or_create_collection(IMAGE_COLLECTION, metadata=cosine)
        self.registry_file = Path(registry)

    # ------------------------------------------------------------------ écriture
    @staticmethod
    def _upsert(col, ids, docs, metas, vecs, batch: int = 256) -> None:
        for i in range(0, len(ids), batch):
            col.upsert(ids=ids[i:i + batch], documents=docs[i:i + batch], metadatas=metas[i:i + batch],
                       embeddings=vecs[i:i + batch])

    def add_text(self, ids, docs, metas, vecs) -> None:
        self._upsert(self.text, ids, docs, metas, vecs)

    def add_images(self, ids, docs, metas, vecs) -> None:
        self._upsert(self.images, ids, docs, metas, vecs)

    def delete_doc(self, doc_id: str) -> None:
        for col in (self.text, self.images):
            col.delete(where={"doc_id": doc_id})

    # ------------------------------------------------------------------ lecture
    def query_text(self, vec: list[float], k: int = 5, doc_ids=None, kinds=None) -> list[Hit]:
        n = self.text.count()
        if n == 0:
            return []
        res = self.text.query(query_embeddings=[vec], n_results=min(k, n), where=_where(doc_ids, kinds))
        return _to_hits(res, "texte")

    def query_images(self, vec: list[float], k: int = 5, doc_ids=None) -> list[Hit]:
        if self.images.count() == 0:
            return []
        res = self.images.query(query_embeddings=[vec], n_results=min(k, self.images.count()), where=_where(doc_ids, None))
        for key in ("ids", "documents", "metadatas", "distances"):
            if not res[key][0]:
                return []
        return _to_hits(res, "image")

    def outline(self, doc_ids=None, max_sections: int = 14) -> str:
        """Description courte des documents consultables (noms, pages, grandes sections) pour orienter l'agent."""
        where = _where(doc_ids, None)
        metas = self.text.get(where=where, include=["metadatas"])["metadatas"] if self.text.count() else []
        docs: dict[str, dict] = {}
        for m in sorted(metas, key=lambda m: (m["doc"], int(m["page"]))):
            d = docs.setdefault(m["doc"], {"pages": 0, "sections": []})
            d["pages"] = max(d["pages"], int(m["page"]))
            sec = (m.get("section") or "").strip()
            if sec and sec not in d["sections"] and len(d["sections"]) < max_sections:
                d["sections"].append(sec[:60])
        return "\n".join(f"- {name} ({d['pages']} pages) ; sections : " + (" | ".join(d["sections"]) or "non détectées")
                         for name, d in docs.items())

    def counts(self, doc_id: str | None = None) -> dict:
        w = {"doc_id": doc_id} if doc_id else None
        kinds = {}
        for kind in ("texte", "tableau", "figure"):
            where = {"$and": [{"kind": kind}] + ([w] if w else [])} if w else {"kind": kind}
            kinds[kind] = len(self.text.get(where=where, include=[])["ids"])
        return kinds

    # ------------------------------------------------------------------ registre des documents
    def documents(self) -> dict[str, dict]:
        if self.registry_file.is_file():
            try:
                return json.loads(self.registry_file.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                return {}
        return {}

    def _save_registry(self, data: dict) -> None:
        self.registry_file.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.registry_file.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
        os.replace(tmp, self.registry_file)     # écriture atomique : jamais de fichier à moitié écrit

    def register(self, doc_id: str, info: dict) -> None:
        data = self.documents()
        data[doc_id] = {**info, "indexed_at": datetime.now().isoformat(timespec="seconds")}
        self._save_registry(data)

    def unregister(self, doc_id: str) -> None:
        data = self.documents()
        data.pop(doc_id, None)
        self._save_registry(data)

    def find_by_name(self, name: str) -> list[str]:
        return [d for d, i in self.documents().items() if i.get("name") == name]