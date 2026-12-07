"""Extraction d'un PDF avec PyMuPDF : texte structuré (sections), tableaux (Markdown) et images (intégrées + pages-figures).

Chaque élément conserve sa provenance (document, page, section) : c'est ce qui permet de citer « document, page N ».
"""
from __future__ import annotations

import hashlib
import html
import re
import statistics
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Literal

import pymupdf

from .config import CHUNK_OVERLAP_WORDS, CHUNK_WORDS, LOGO_MAX_PAGES, MIN_IMAGE_SIDE, TABLE_MAX_CHARS

CAPTION_RE = re.compile(r"^\s*(figure|fig\.|abb\.|abbildung|illustration|tableau|table|tabelle)\s*[\dA-Z]+", re.I)
NUMBERED_RE = re.compile(r"^\s*(\d+(\.\d+){0,3}|[A-Z]\.|[IVX]+\.)\s+\S")
PAGE_NUMBER_RE = re.compile(r"^\s*(page\s*)?\d{1,4}(\s*(/|sur|of)\s*\d{1,4})?\s*$", re.I)
VECTOR_FIGURE_MIN_DRAWINGS = 25      # nombre de tracés vectoriels hors tableaux au-delà duquel la page contient un schéma
MARGIN = 0.07                        # bandes haute et basse de la page (en-têtes et pieds de page)


@dataclass
class Passage:
    kind: Literal["texte", "tableau"]
    page: int
    text: str
    section: str = ""
    chunk: int = 0
    caption: str = ""


@dataclass
class Figure:
    path: Path
    page: int
    origin: Literal["image", "page"]      # image intégrée au PDF ou page rendue (schéma vectoriel)
    caption: str = ""
    section: str = ""


@dataclass
class Extraction:
    pdf: Path
    doc_id: str
    name: str
    pages: int
    title: str
    passages: list[Passage] = field(default_factory=list)
    figures: list[Figure] = field(default_factory=list)

    def stats(self) -> dict:
        return {"pages": self.pages, "passages": sum(p.kind == "texte" for p in self.passages),
                "tableaux": sum(p.kind == "tableau" for p in self.passages), "figures": len(self.figures)}


# ------------------------------------------------------------------ utilitaires texte
def file_id(path: Path, n: int = 16) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()[:n]


def clean_text(text: str) -> str:
    text = text.replace("\xad", "").replace("\x0c", " ")
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)          # mot coupé en fin de ligne
    return re.sub(r"\s+", " ", text).strip()


def chunk_words(text: str, size: int = CHUNK_WORDS, overlap: int = CHUNK_OVERLAP_WORDS) -> list[str]:
    """Fragments d'environ `size` mots, coupés de préférence en fin de phrase, avec chevauchement de `overlap` mots."""
    if not 0 <= overlap < size:
        raise ValueError("overlap doit être inférieur à size")
    words = text.split()
    if len(words) <= size:
        return [" ".join(words)] if words else []
    chunks, start = [], 0
    while start < len(words):
        end = min(start + size, len(words))
        if end < len(words):
            for k in range(end, start + int(size * 0.7), -1):   # dernière fin de phrase dans les 30 % finaux
                if words[k - 1].endswith((".", "!", "?", ":", ";")):
                    end = k
                    break
        chunks.append(" ".join(words[start:end]))
        if end >= len(words):
            break
        start = max(end - overlap, start + 1)
    return chunks


# ------------------------------------------------------------------ images
def _save_embedded(doc: pymupdf.Document, xref: int, dest: Path) -> Path | None:
    """Enregistre une image intégrée en PNG en réappliquant son masque de transparence."""
    try:
        pix = pymupdf.Pixmap(doc, xref)
        smask = (doc.extract_image(xref) or {}).get("smask", 0)
        if smask:
            pix = pymupdf.Pixmap(pix, pymupdf.Pixmap(doc, smask))
        if pix.colorspace and pix.colorspace.n not in (1, 3):   # CMYK → RVB
            pix = pymupdf.Pixmap(pymupdf.csRGB, pix)
        dest = dest.with_suffix(".png")
        pix.save(dest)
        return dest
    except Exception:   # image corrompue : on continue
        return None


def _logo_xrefs(doc: pymupdf.Document) -> set[int]:
    """Images qui se répètent sur de nombreuses pages (logo, filigrane) : sans intérêt pour la recherche."""
    if len(doc) <= LOGO_MAX_PAGES * 2:
        return set()
    by_hash: dict[str, set[int]] = {}
    pages_of: dict[int, set[int]] = {}
    for n, page in enumerate(doc):
        for info in page.get_images(full=True):
            pages_of.setdefault(info[0], set()).add(n)
    xrefs = {}
    for xref, pages in pages_of.items():
        try:
            data = doc.extract_image(xref)["image"]
        except Exception:
            continue
        key = hashlib.md5(data).hexdigest()
        by_hash.setdefault(key, set()).update(pages)
        xrefs[xref] = key
    return {x for x, k in xrefs.items() if len(by_hash[k]) > LOGO_MAX_PAGES}


# ------------------------------------------------------------------ pages : blocs de texte
@dataclass
class _Block:
    text: str
    bbox: tuple
    size: float
    lines: int
    bold: bool


def _page_blocks(page: pymupdf.Page, skip: list[pymupdf.Rect]) -> list[_Block]:
    out = []
    for b in page.get_text("dict", sort=True).get("blocks", []):
        if b.get("type") != 0:
            continue
        rect = pymupdf.Rect(b["bbox"])
        center = pymupdf.Point((rect.x0 + rect.x1) / 2, (rect.y0 + rect.y1) / 2)
        if any(center in r for r in skip):      # déjà couvert par un tableau
            continue
        sizes, bolds, chars, parts = [], 0, 0, []
        for line in b["lines"]:
            txt = "".join(s["text"] for s in line["spans"])
            parts.append(txt)
            for s in line["spans"]:
                n = len(s["text"].strip())
                if n:
                    sizes += [s["size"]] * n
                    chars += n
                    bolds += n if (s["flags"] & 16 or "bold" in s["font"].lower()) else 0
        text = clean_text("\n".join(parts))
        if text and sizes:
            out.append(_Block(text, tuple(b["bbox"]), max(sizes), len(b["lines"]), bolds / max(chars, 1) > 0.6))
    return out


def _is_heading(b: _Block, body: float) -> bool:
    """Titre de section : bloc court de 1 à 2 lignes, plus grand que le corps, ou en gras et numéroté."""
    if len(b.text) > 120 or b.lines > 2 or CAPTION_RE.match(b.text) or b.text.rstrip().endswith((".", ";", ",")):
        return b.size >= body * 1.3 and len(b.text) <= 80 and b.lines <= 2 and not CAPTION_RE.match(b.text)
    return b.size >= body * 1.15 or (b.bold and (bool(NUMBERED_RE.match(b.text)) or b.size >= body * 1.05))


def _repeated_margin_texts(pages_blocks: list[list[_Block]], heights: list[float]) -> set[str]:
    """En-têtes et pieds de page : textes courts des marges qui reviennent sur au moins 30 % des pages."""
    count: Counter = Counter()
    for blocks, h in zip(pages_blocks, heights):
        seen = {re.sub(r"\d+", "#", b.text.lower()) for b in blocks
                if len(b.text) < 100 and (b.bbox[3] < h * MARGIN * 1.6 or b.bbox[1] > h * (1 - MARGIN * 1.6))}
        count.update(seen)
    limit = max(3, int(0.3 * len(pages_blocks)))
    return {t for t, n in count.items() if n >= limit}


def _nearest_caption(blocks: list[_Block], rect: pymupdf.Rect) -> str:
    caps = [b for b in blocks if CAPTION_RE.match(b.text)]
    if not caps:
        return ""
    gap = lambda b: min(abs(b.bbox[1] - rect.y1), abs(b.bbox[3] - rect.y0))  # noqa: E731
    best = min(caps, key=gap)
    return best.text[:300] if gap(best) < 120 else ""


def _split_table(md: str, caption: str) -> list[str]:
    """Un grand tableau est coupé par groupes de lignes, l'en-tête étant répété pour que chaque morceau reste lisible."""
    head = f"{caption}\n" if caption else ""
    if len(md) + len(head) <= TABLE_MAX_CHARS:
        return [head + md]
    lines = md.splitlines()
    header, rows = lines[:2], lines[2:]
    parts, cur = [], []
    for row in rows:
        if cur and len("\n".join(header + cur + [row])) > TABLE_MAX_CHARS:
            parts.append(head + "\n".join(header + cur))
            cur = []
        cur.append(row)
    if cur:
        parts.append(head + "\n".join(header + cur))
    return parts


# ------------------------------------------------------------------ extraction complète
def extract_pdf(pdf_path: str | Path, out_dir: str | Path, render: Literal["auto", "all", "none"] = "auto",
                dpi: int = 130, max_renders: int = 80, progress: Callable[[float, str], None] | None = None) -> Extraction:
    pdf_path = Path(pdf_path).resolve()
    if not pdf_path.is_file():
        raise FileNotFoundError(pdf_path)
    doc_id = file_id(pdf_path)
    base = Path(out_dir) / doc_id
    (base / "images").mkdir(parents=True, exist_ok=True)
    (base / "pages").mkdir(parents=True, exist_ok=True)
    say = progress or (lambda f, m: None)

    with pymupdf.open(pdf_path) as doc:
        ext = Extraction(pdf_path, doc_id, pdf_path.name, len(doc), (doc.metadata or {}).get("title") or pdf_path.stem)
        logos = _logo_xrefs(doc)

        # Passe 1 : tableaux et blocs de texte de toutes les pages
        tables, blocks, heights = [], [], []
        for n, page in enumerate(doc):
            say(0.3 * n / max(len(doc), 1), f"Lecture de la page {n + 1}/{len(doc)}")
            try:
                found = [t for t in page.find_tables().tables if t.row_count >= 2 and t.col_count >= 2]
            except Exception:
                found = []
            tables.append(found)
            blocks.append(_page_blocks(page, [pymupdf.Rect(t.bbox) for t in found]))
            heights.append(page.rect.height)

        margins = _repeated_margin_texts(blocks, heights)
        sizes = [b.size for bl in blocks for b in bl for _ in range(min(len(b.text), 300) // 20 + 1)]
        body = statistics.median(sizes) if sizes else 10.0

        section = ""
        for n, page in enumerate(doc):
            say(0.3 + 0.6 * n / max(len(doc), 1), f"Extraction de la page {n + 1}/{len(doc)}")
            h, page_no = heights[n], n + 1
            segments: list[tuple[str, list[str]]] = []      # (section, paragraphes)
            kept: list[_Block] = []
            for b in blocks[n]:
                in_margin = b.bbox[3] < h * MARGIN or b.bbox[1] > h * (1 - MARGIN)
                if PAGE_NUMBER_RE.match(b.text) or re.sub(r"\d+", "#", b.text.lower()) in margins or (in_margin and len(b.text) < 40):
                    continue
                kept.append(b)
                if _is_heading(b, body):
                    section = b.text
                    segments.append((section, []))
                    continue
                if not segments:
                    segments.append((section, []))
                segments[-1][1].append(b.text)

            k = 0
            for sec, paras in segments:
                text = " ".join(paras).strip()
                if len(text) < 25:
                    continue
                for piece in chunk_words(text):
                    ext.passages.append(Passage("texte", page_no, piece, sec, k))
                    k += 1

            for t, tab in enumerate(tables[n]):
                try:
                    md = html.unescape(tab.to_markdown(clean=True)).replace("<br>", " ").strip()     # PyMuPDF échappe les apostrophes (&#x27;)
                except Exception:
                    continue
                if len(re.sub(r"[\s|:\-]", "", md)) < 15:
                    continue
                cap = _nearest_caption(blocks[n], pymupdf.Rect(tab.bbox))
                for part, text in enumerate(_split_table(md, cap)):
                    ext.passages.append(Passage("tableau", page_no, text, section, t * 100 + part, cap))

            # images intégrées
            kept_images = 0
            seen: set[int] = set()
            for i, info in enumerate(page.get_images(full=True)):
                xref = info[0]
                if xref in seen or xref in logos:
                    continue
                seen.add(xref)
                w, hh = info[2], info[3]
                if min(w, hh) < MIN_IMAGE_SIDE or w * hh < 120 * 120:
                    continue
                saved = _save_embedded(doc, xref, base / "images" / f"p{page_no:03d}_i{i:02d}")
                if saved:
                    rects = page.get_image_rects(xref)
                    cap = _nearest_caption(blocks[n], rects[0]) if rects else ""
                    ext.figures.append(Figure(saved, page_no, "image", cap, section))
                    kept_images += 1

            # page rendue : schémas vectoriels (non extractibles comme images)
            if render != "none" and sum(f.origin == "page" for f in ext.figures) < max_renders:
                outside = 0
                if render == "auto":
                    table_rects = [pymupdf.Rect(t.bbox) for t in tables[n]]
                    try:
                        outside = sum(1 for d in page.get_drawings() if not any(d["rect"].intersects(r) for r in table_rects))
                    except Exception:
                        outside = 0
                if render == "all" or outside >= VECTOR_FIGURE_MIN_DRAWINGS:
                    dest = base / "pages" / f"p{page_no:03d}.png"
                    page.get_pixmap(dpi=dpi).save(dest)
                    caps = " | ".join(b.text[:200] for b in kept if CAPTION_RE.match(b.text))
                    ext.figures.append(Figure(dest, page_no, "page", caps or " ".join(b.text for b in kept)[:250], section))
    say(1.0, "Extraction terminée")
    return ext