"""Éléments visuels de l'interface : feuille de style, en-tête, badges et cartes de sources."""
from __future__ import annotations

import base64
import html
import io
from functools import lru_cache
from pathlib import Path

from PIL import Image

from .imaging import to_rgb

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
html, body, [class*="css"], .stApp { font-family: 'Inter', system-ui, -apple-system, 'Segoe UI', sans-serif; }
#MainMenu, footer, .stDeployButton { visibility: hidden; height: 0; }
/* bouton pour rouvrir la barre latérale (document, options) quand elle a été repliée */
[data-testid="stExpandSidebarButton"], [data-testid="stSidebarCollapsedControl"] { visibility: visible !important; opacity: 1 !important; }
[data-testid="stExpandSidebarButton"] { background:#0B1220; border-radius:10px; }
[data-testid="stExpandSidebarButton"] svg, [data-testid="stExpandSidebarButton"] span { color:#fff; fill:#fff; }
[data-testid="stHeader"] { background: transparent; }
.block-container { padding-top: 1.2rem; max-width: 1080px; }

/* En-tête */
.md-topbar { display:flex; align-items:center; justify-content:space-between; padding:.9rem 1.2rem; margin-bottom:1rem;
  background:#fff; border:1px solid #E3E6EB; border-radius:14px; box-shadow:0 1px 2px rgba(16,24,40,.04); }
.md-brand { display:flex; align-items:center; gap:.75rem; }
.md-brand .name { font-weight:700; font-size:1.15rem; letter-spacing:-.01em; color:#0F1318; line-height:1.1; }
.md-brand .tag { font-size:.78rem; color:#6B7280; }
.md-chips { display:flex; gap:.5rem; align-items:center; flex-wrap:wrap; justify-content:flex-end; }
.md-chip { font-size:.76rem; padding:.28rem .65rem; border-radius:999px; border:1px solid #E3E6EB; background:#F9FAFB; color:#374151; white-space:nowrap; }
.md-chip.ok { color:#0B6B4D; background:#ECFDF3; border-color:#ABEFC6; }
.md-chip.off { color:#B42318; background:#FEF3F2; border-color:#FECDCA; }
.md-dot { display:inline-block; width:.5rem; height:.5rem; border-radius:50%; margin-right:.4rem; background:currentColor; }

/* Barre latérale */
[data-testid="stSidebar"] { border-right:1px solid #1F2937; }
[data-testid="stSidebar"] .md-side-brand { display:flex; align-items:center; gap:.6rem; padding:.2rem 0 1rem; }
[data-testid="stSidebar"] .md-side-brand span { font-weight:700; font-size:1.1rem; color:#fff; }
.md-label { font-size:.7rem; font-weight:600; letter-spacing:.09em; text-transform:uppercase; color:#8B95A5; margin:1.1rem 0 .4rem; }
.md-doc { background:#1A212B; border:1px solid #2A3441; border-radius:12px; padding:.8rem .9rem; margin:.4rem 0 .6rem; }
.md-doc .t { font-weight:600; font-size:.88rem; color:#fff; margin-bottom:.35rem; word-break:break-word; }
.md-doc .s { font-size:.78rem; color:#AEB8C7; line-height:1.55; }
.md-doc .ok { color:#4ADE9A; } .md-doc .warn { color:#FBBF24; }
[data-testid="stSidebar"] .stButton > button { width:100%; border-radius:10px; font-weight:600; }
.stButton > button { border-radius:10px; font-weight:600; white-space:normal; height:auto; min-height:2.6rem; line-height:1.3; }
.stButton > button p, .stButton > button div { white-space:normal !important; overflow:visible !important; text-overflow:clip !important; }

/* Zone de dépôt de PDF : libellés en français */
[data-testid="stFileUploaderDropzoneInstructions"] > div > span, [data-testid="stFileUploaderDropzoneInstructions"] > div > small { display:none; }
[data-testid="stFileUploaderDropzoneInstructions"] > div::before { content:"Glissez un PDF ici (200 Mo max.)"; font-size:.8rem; color:#AEB8C7; }
[data-testid="stFileUploaderDropzone"] button, [data-testid="stFileUploaderDropzone"] button * { font-size:0; }
[data-testid="stFileUploaderDropzone"] button::after { content:"Parcourir"; font-size:.85rem; }
[data-testid="stSidebar"] label p { font-size:.82rem; }
.stButton > button[kind="primary"] { background:#2457F5; border:0; }

/* Conversation */
[data-testid="stChatMessage"] { background:#fff; border:1px solid #E3E6EB; border-radius:14px; padding:1rem 1.15rem; margin-bottom:.8rem;
  box-shadow:0 1px 2px rgba(16,24,40,.04); }
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) { background:#EEF3FF; border-color:#D6E2FF; }
[data-testid="stChatInput"] { border-radius:14px; }
.md-hero { text-align:center; padding:2.6rem 1rem 1.4rem; }
.md-hero h2 { font-weight:700; letter-spacing:-.02em; color:#0F1318; margin:.2rem 0 .4rem; }
.md-hero p { color:#6B7280; max-width:34rem; margin:0 auto; }
.md-notice { background:#FFFBEB; border:1px solid #FDE68A; color:#7A4B03; padding:.8rem 1rem; border-radius:12px; font-size:.9rem; margin-bottom:1rem; }

/* Sources */
.md-card .thumb { width:100%; height:130px; object-fit:contain; background:#fff; border:1px solid #E3E6EB; border-radius:8px; margin-bottom:.5rem; }
.md-draft { border:1px solid #D6E0F5; background:#F5F8FF; border-radius:14px; padding:1rem 1.1rem; margin:.6rem 0; }
.md-draft .h { font-size:.72rem; font-weight:600; letter-spacing:.08em; text-transform:uppercase; color:#1D4ED8; margin-bottom:.4rem; }
.md-draft .t { font-weight:600; color:#0B1220; margin-bottom:.3rem; }
.md-draft .d { color:#374151; font-size:.9rem; line-height:1.45; }
.md-draft .w { margin-top:.6rem; background:#FFFBEB; border:1px solid #FDE68A; color:#7A4B03; border-radius:10px; padding:.45rem .7rem; font-size:.85rem; }
.md-draft .st { margin-top:.7rem; font-size:.88rem; font-weight:600; }
.md-draft .st.done { color:#047857; } .md-draft .st.no { color:#B45309; } .md-draft .st.wait { color:#1D4ED8; }
.md-veh { display:flex; gap:.6rem; align-items:center; background:#F3F4F6; border-radius:12px; padding:.55rem .9rem; margin:.2rem 0 1rem; font-size:.88rem; color:#374151; }
.md-veh b { color:#0B1220; }
.md-src-title { font-size:.72rem; font-weight:600; letter-spacing:.08em; text-transform:uppercase; color:#6B7280; margin:.9rem 0 .5rem; }
.md-card { background:#F9FAFB; border:1px solid #E3E6EB; border-radius:12px; padding:.7rem .8rem; height:100%; }
.md-card .top { display:flex; align-items:center; gap:.45rem; margin-bottom:.35rem; flex-wrap:wrap; }
.md-card .ref { font-weight:700; font-size:.8rem; color:#2457F5; }
.md-card .where { font-size:.76rem; color:#4B5563; font-weight:500; }
.md-card .snip { font-size:.78rem; color:#374151; line-height:1.45; }
.md-badge { font-size:.66rem; font-weight:600; padding:.12rem .5rem; border-radius:999px; text-transform:uppercase; letter-spacing:.04em; }
.md-badge.texte { background:#E8EEFF; color:#1E40AF; } .md-badge.tableau { background:#E6F6EF; color:#0B6B4D; }
.md-badge.figure { background:#FFF1E0; color:#9A4A00; }
.md-foot { text-align:center; font-size:.74rem; color:#8B95A5; margin-top:1.2rem; }
</style>
"""

LOGO = ('<svg width="{s}" height="{s}" viewBox="0 0 40 40" fill="none" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">'
        '<rect width="40" height="40" rx="10" fill="#2457F5"/><path d="M11 28V12l9 10 9-10v16" stroke="#fff" stroke-width="3" '
        'stroke-linecap="round" stroke-linejoin="round"/></svg>')

ASSISTANT_AVATAR = ("data:image/svg+xml;utf8," + LOGO.format(s=32).replace("#", "%23").replace('"', "'"))
USER_AVATAR = ("data:image/svg+xml;utf8,<svg xmlns='http://www.w3.org/2000/svg' width='32' height='32' viewBox='0 0 32 32'>"
               "<circle cx='16' cy='16' r='16' fill='%23111827'/><circle cx='16' cy='12.5' r='5' fill='%23fff'/>"
               "<path d='M6 27c1.5-5 5.5-7.5 10-7.5S24.5 22 26 27' fill='%23fff'/></svg>")

KIND_LABEL = {"texte": "Texte", "tableau": "Tableau", "figure": "Figure"}


def topbar(service_ok: bool, doc_name: str | None) -> str:
    status = ('<span class="md-chip ok"><span class="md-dot"></span>Service en ligne</span>' if service_ok
              else '<span class="md-chip off"><span class="md-dot"></span>Service hors ligne</span>')
    doc = f'<span class="md-chip">📄 {html.escape(doc_name)}</span>' if doc_name else '<span class="md-chip">Aucun document</span>'
    return (f'<div class="md-topbar"><div class="md-brand">{LOGO.format(s=38)}<div><div class="name">MaintiDoc</div>'
            f'<div class="tag">Assistant documentaire de maintenance</div></div></div><div class="md-chips">{doc}{status}</div></div>')


@lru_cache(maxsize=128)
def thumb_uri(path: str, mtime: float) -> str:
    """Miniature JPEG intégrée à la carte (pas de fichier à servir, rendu identique dans toutes les colonnes)."""
    with Image.open(path) as im:
        im = to_rgb(im)
        im.thumbnail((420, 300))
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=80)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def source_card_html(n: int, hit: dict, snippet_chars: int = 190) -> str:
    snippet = " ".join(hit["text"].split())
    snippet = snippet[:snippet_chars].rstrip() + ("…" if len(snippet) > snippet_chars else "")
    kind = hit["kind"]
    where = f"{html.escape(hit['doc'])} · p.{hit['page']}"
    img = figure_path(hit)
    thumb = f'<img class="thumb" alt="Figure page {hit["page"]}" src="{thumb_uri(img, Path(img).stat().st_mtime)}"/>' if img else ""
    return (f'<div class="md-card">{thumb}<div class="top"><span class="ref">[{n}]</span><span class="md-badge {kind}">{KIND_LABEL[kind]}</span>'
            f'<span class="where">{where}</span></div><div class="snip">{html.escape(snippet)}</div></div>')


def figure_path(hit: dict) -> str | None:
    p = hit.get("image_path")
    return p if p and Path(p).is_file() else None


DRAFT_STATUS = {
    "": ("wait", "En attente de votre décision — rien n'est créé tant que vous n'avez pas approuvé."),
    "cancelled": ("no", "Brouillon refusé : aucun ticket n'a été créé."),
    "expired": ("no", "Validation expirée : aucun ticket n'a été créé. Refaites la demande."),
    "invalid": ("no", "Validation non conforme au contenu affiché : aucun ticket n'a été créé."),
    "error": ("no", "Le service de maintenance a refusé la création : aucun ticket n'a été créé."),
}


def draft_card_html(draft: dict, outcome: str = "", ticket: dict | None = None) -> str:
    """Brouillon de ticket tel que l'humain le valide (le contenu affiché est celui que l'approbation engage)."""
    if outcome == "done" and ticket:
        cls, status = "done", (f"Ticket {html.escape(ticket['ticket_id'])} "
                               + ("déjà existant : doublon évité." if ticket.get("duplicate") else "créé."))
    else:
        cls, status = DRAFT_STATUS.get(outcome, DRAFT_STATUS["error"])
    warn = "".join(f'<div class="w">⚠ {html.escape(w)}</div>' for w in draft.get("warnings", []))
    body = html.escape(draft["description"]).replace("\n", "<br>")
    return (f'<div class="md-draft"><div class="h">Brouillon de ticket · {html.escape(draft["equipment_id"])}</div>'
            f'<div class="t">{html.escape(draft["title"])}</div><div class="d">{body}</div>{warn}'
            f'<div class="st {cls}">{status}</div></div>')


def vehicle_html(equipment_id: str, name: str, user: str) -> str:
    return (f'<div class="md-veh">🚗 <span><b>{html.escape(equipment_id)}</b> · {html.escape(name)}</span>'
            f'<span style="margin-left:auto">Connecté : <b>{html.escape(user)}</b></span></div>')
