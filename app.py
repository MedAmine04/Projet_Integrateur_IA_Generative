"""MaintiDoc — interface de chat. Lancement depuis la racine du projet :  streamlit run app.py"""
import logging
import uuid
from pathlib import Path

import streamlit as st

from maintidoc import uploads
from maintidoc.colab_client import ServiceUnavailable
from maintidoc.config import PDF_DIR
from maintidoc.extraction import file_id
from maintidoc.indexing import index_pdf
from maintidoc.profiles import PROFILES
from maintidoc.services import build_services
from maintidoc import ui

st.set_page_config(page_title="MaintiDoc", page_icon="🔧", layout="wide", initial_sidebar_state="expanded")
st.markdown(ui.CSS, unsafe_allow_html=True)

STEP_LABELS = {"search_text": "Recherche dans les textes…", "search_tables": "Consultation des tableaux…",
               "search_figures": "Recherche de figures et de schémas…", "analyze_photo": "Analyse de la photo…",
               "get_equipment_history": "Consultation de l'historique du véhicule…", "get_open_tickets": "Vérification des tickets ouverts…",
               "propose_ticket": "Préparation du brouillon de ticket…"}
SUGGESTIONS = ["Que signifie un voyant orange au tableau de bord ?", "Comment vérifier le niveau d'huile moteur ?",
               "Quelles sont les pressions de pneus recommandées ?"]
VEHICLE_SUGGESTIONS = ["Que signifie ce voyant et est-ce déjà arrivé sur ce véhicule ?", "Quels tickets sont ouverts sur ce véhicule ?",
                       "Prépare un ticket pour le dernier problème signalé"]
RENDER_MODES = {"Détection automatique": "auto", "Toutes les pages": "all", "Aucune": "none"}
logging.basicConfig(level=logging.INFO)
log = logging.getLogger("maintidoc")


def diagnose(exc: Exception) -> str:
    """Cause probable en une ligne (sans adresse ni nom de modèle) pour guider l'utilisateur."""
    name, msg = type(exc).__name__.lower(), str(exc).lower()
    if "timeout" in name or "timed out" in msg or "524" in msg or "504" in msg:
        return "_Cause probable : délai dépassé (le modèle de génération démarre ou est surchargé). Réessayez dans une minute._"
    if "404" in msg or "not found" in msg:
        return "_Cause probable : le modèle de génération n'est pas disponible sur le serveur de calcul (téléchargement non terminé ?)._"
    if "connect" in name or "connect" in msg or "refused" in msg or "502" in msg or "530" in msg or "1033" in msg:
        return "_Cause probable : adresse du serveur de calcul périmée. Recopiez le bloc .env affiché par Colab, puis relancez l'application._"
    return f"_Type d'erreur : {type(exc).__name__} (détail dans le terminal)._"


UNAVAILABLE = "Le service d'analyse est momentanément indisponible. Vérifiez que le serveur de calcul est démarré, puis réessayez."


# ------------------------------------------------------------------ ressources
@st.cache_resource(show_spinner=False)
def get_services():
    return build_services()


@st.cache_data(ttl=20, show_spinner=False)
def get_status() -> dict:
    return get_services().status()


@st.cache_data(show_spinner=False)
def pdf_id(path: str, mtime: float, size: int) -> str:
    return file_id(Path(path))


def list_pdfs() -> list[Path]:
    return sorted(PDF_DIR.glob("*.pdf"), key=lambda p: p.name.lower()) if PDF_DIR.is_dir() else []


services = get_services()
status = get_status()
documents = services.store.documents()

# ------------------------------------------------------------------ état de session
ss = st.session_state
ss.setdefault("messages", [])
ss.setdefault("thread", uuid.uuid4().hex)
ss.setdefault("scope", {"ids": []})
ss.setdefault("assistant", None)
ss.setdefault("upload_n", 0)
ss.setdefault("pending", None)      # brouillon de ticket en attente de validation humaine
ss.setdefault("ctx", None)
if "_select" in ss:                     # sélection programmée (après un téléversement), avant la création du widget
    ss["doc_name"] = ss.pop("_select")


def new_conversation() -> None:
    ss.messages, ss.assistant, ss.thread, ss.pending = [], None, uuid.uuid4().hex, None


# ------------------------------------------------------------------ barre latérale
with st.sidebar:
    st.markdown(f'<div class="md-side-brand">{ui.LOGO.format(s=30)}<span>MaintiDoc</span></div>', unsafe_allow_html=True)
    st.markdown('<div class="md-label">Maintenance</div>', unsafe_allow_html=True)
    profile_id = st.selectbox("Utilisateur", list(PROFILES), format_func=lambda k: PROFILES[k].label, key="profile_id",
                              label_visibility="collapsed")
    profile = PROFILES[profile_id]
    fleet = {e["id"]: e["name"] for e in services.maintenance_store.equipments(profile.equipments)}
    if ss.get("vehicle_id") not in [None, *fleet]:
        ss["vehicle_id"] = None                                 # le profil a changé : ce véhicule n'est plus dans son périmètre
    vehicle = st.selectbox("Véhicule", [None, *fleet], key="vehicle_id", label_visibility="collapsed",
                           format_func=lambda v: "Aucun véhicule" if v is None else f"{v} · {fleet[v]}")
    if vehicle and profile.role == "viewer":
        st.caption("Consultation seule : la création de ticket n'est pas autorisée pour ce profil.")

    st.markdown('<div class="md-label">Documentation</div>', unsafe_allow_html=True)

    pdfs = list_pdfs()
    active = None
    if pdfs:
        names = [p.name for p in pdfs]
        choice = st.selectbox("Document actif", names, key="doc_name", label_visibility="collapsed")
        active = next(p for p in pdfs if p.name == choice)
    up = st.file_uploader("Ajouter un document PDF", type=["pdf"], key=f"up_{ss.upload_n}")
    if up is not None:
        try:
            saved = uploads.save_pdf(up.getvalue(), up.name)
            ss.upload_n += 1
            ss["_select"] = saved.name
            st.rerun()
        except uploads.UploadError as exc:
            st.error(str(exc))

    doc_id = pdf_id(str(active), active.stat().st_mtime, active.stat().st_size) if active else None
    info = documents.get(doc_id) if doc_id else None
    ready = info is not None
    if active:
        if ready:
            st.markdown(f'<div class="md-doc"><div class="t">{active.name}</div><div class="s"><span class="ok">● Prêt</span><br>'
                        f'{info["pages"]} pages · {info["passages"]} passages<br>{info["tableaux"]} tableaux · {info["figures"]} figures</div></div>',
                        unsafe_allow_html=True)
        else:
            st.markdown(f'<div class="md-doc"><div class="t">{active.name}</div><div class="s"><span class="warn">● À préparer</span><br>'
                        'Le document doit être analysé avant les questions.</div></div>', unsafe_allow_html=True)

    with st.expander("Options du document"):
        analyze_figs = st.checkbox("Analyser les figures", value=True, help="Décrit chaque image pour la rendre interrogeable. Plus long, recommandé.")
        render_label = st.selectbox("Pages-schémas", list(RENDER_MODES), help="Pages dont les schémas sont dessinés en vectoriel : elles sont capturées en image.")
        force = st.checkbox("Ré-analyser même si déjà prêt", value=False) if ready else False
        show_trace = st.checkbox("Afficher le détail des recherches", value=False)

    if active and (not ready or force):
        if st.button("Préparer le document" if not ready else "Ré-analyser le document", type="primary"):
            with st.status("Préparation du document…", expanded=True) as box:
                bar = st.progress(0.0)

                def progress(frac: float, msg: str) -> None:
                    bar.progress(min(max(frac, 0.0), 1.0))
                    box.update(label=msg)

                try:
                    res = index_pdf(active, services.compute, services.store, services.vision if analyze_figs else None,
                                    force=True, render=RENDER_MODES[render_label], progress=progress)
                    box.update(label=f"Document prêt : {res['pages']} pages, {res['figures']} figures", state="complete")
                except ServiceUnavailable as exc:
                    box.update(label="Préparation impossible", state="error")
                    st.error(str(exc))
                except Exception:
                    box.update(label="Préparation impossible", state="error")
                    st.error("Le document n'a pas pu être analysé. Vérifiez qu'il s'agit d'un PDF lisible.")
                else:
                    st.rerun()
    if ready and st.button("Supprimer l'index du document"):
        services.store.delete_doc(doc_id)
        services.store.unregister(doc_id)
        st.rerun()

    st.markdown('<div class="md-label">Conversation</div>', unsafe_allow_html=True)
    if st.button("Nouvelle conversation"):
        new_conversation()
        st.rerun()
    st.markdown('<div class="md-label">État du service</div>', unsafe_allow_html=True)
    st.caption(("🟢 Calcul et indexation : en ligne" if status["calcul"] else "🔴 Calcul et indexation : hors ligne"))
    st.caption(("🟢 Génération de réponses : en ligne" if status["generation"] else "🔴 Génération de réponses : hors ligne"))
    if st.button("Actualiser"):
        get_status.clear()
        st.rerun()

# changement de document : la conversation repart de zéro (le contexte ne doit pas mélanger deux documentations)
if ss["scope"]["ids"] != ([doc_id] if doc_id else []):
    if ss["scope"]["ids"]:
        new_conversation()
    ss["scope"]["ids"] = [doc_id] if doc_id else []

# changement d'utilisateur ou de véhicule : nouvelle conversation (ni l'historique ni les droits ne doivent se mélanger)
if ss["ctx"] != (profile_id, vehicle):
    if ss["ctx"] is not None:
        new_conversation()
    ss["ctx"] = (profile_id, vehicle)

# ------------------------------------------------------------------ zone principale
st.markdown(ui.topbar(status["calcul"] and status["generation"], active.name if active else None), unsafe_allow_html=True)
if vehicle:
    st.markdown(ui.vehicle_html(vehicle, fleet[vehicle], profile.display), unsafe_allow_html=True)


def render_sources(msg: dict) -> None:
    sources = {n: h for n, h in msg["sources"]}
    cited = [n for n in msg["cited"] if n in sources]
    others = [n for n in sources if n not in cited]

    def grid(numbers: list[int]) -> None:
        for i in range(0, len(numbers), 3):
            for col, n in zip(st.columns(3), numbers[i:i + 3]):
                with col:
                    st.markdown(ui.source_card_html(n, sources[n]), unsafe_allow_html=True)

    if cited:
        st.markdown('<div class="md-src-title">Sources citées</div>', unsafe_allow_html=True)
        grid(cited)
    if others:
        with st.expander(f"{'Autres passages consultés' if cited else 'Passages consultés'} ({len(others)})", expanded=not cited):
            grid(others)


def render_maintenance(m: dict) -> None:
    if m.get("history"):
        with st.expander(f"Historique du véhicule ({len(m['history'])} interventions)"):
            for h in m["history"]:
                st.markdown(f"**{h['date']}** · {h['technician']} — {h['summary']}")
    if m.get("tickets"):
        with st.expander(f"Tickets ouverts ({len(m['tickets'])})"):
            for t in m["tickets"]:
                st.markdown(f"**{t['id']}** · {t['title']} — _{t['created_at'][:10]}_")
    if m.get("draft"):
        st.markdown(ui.draft_card_html(m["draft"], m.get("outcome", ""), m.get("ticket")), unsafe_allow_html=True)


def render_message(msg: dict) -> None:
    if msg["role"] == "user":
        if msg.get("image") and Path(msg["image"]).is_file():
            st.image(msg["image"], width=260)
        st.markdown(msg["text"] or "_Photo envoyée_")
        return
    st.markdown(msg["text"])
    if msg.get("maintenance"):
        render_maintenance(msg["maintenance"])
    if msg.get("sources"):
        render_sources(msg)
    if show_trace and msg.get("steps"):
        with st.expander("Détail des recherches"):
            for s in msg["steps"]:
                if s["kind"] == "action":
                    st.markdown(f"**{STEP_LABELS.get(s['name'], s['name'])}** `{s['args']}`")
                elif s["kind"] == "observation":
                    st.code(s["content"][:1500], language=None)


hero = st.empty()          # vidé dès qu'une question est envoyée (sinon il resterait affiché au-dessus de la conversation)
if not ss.messages:
    with hero.container():
        st.markdown('<div class="md-hero"><h2>Posez une question sur votre documentation</h2>'
                    '<p>Décrivez un symptôme, interrogez un tableau de valeurs, ou joignez la photo d\'un tableau de bord : '
                    'chaque réponse indique les pages de la documentation qui la justifient.</p></div>', unsafe_allow_html=True)
        if ready:
            suggestions = VEHICLE_SUGGESTIONS if vehicle and profile.role != "viewer" else SUGGESTIONS
            for col, suggestion in zip(st.columns(len(suggestions)), suggestions):
                if col.button(suggestion, key=f"sg_{suggestion}"):
                    ss["queued"] = suggestion
                    st.rerun()
        else:
            st.markdown('<div class="md-notice">Sélectionnez un document dans le panneau de gauche, puis cliquez sur '
                        '<b>Préparer le document</b>. Cette étape n\'est nécessaire qu\'une fois par document.</div>', unsafe_allow_html=True)

for m in ss.messages:
    with st.chat_message(m["role"], avatar=ui.USER_AVATAR if m["role"] == "user" else ui.ASSISTANT_AVATAR):
        render_message(m)

if ss.pending:
    st.markdown('<div class="md-notice">Un brouillon de ticket attend votre décision. Relisez-le ci-dessus : le ticket créé sera '
                'exactement ce contenu, et seulement si vous l\'approuvez.</div>', unsafe_allow_html=True)
    ok_col, no_col, _ = st.columns([1.3, 1, 3])
    decision = "approve" if ok_col.button("Approuver et créer le ticket", type="primary", key="approve") else (
        "cancel" if no_col.button("Refuser", key="cancel") else None)
    if decision:
        with st.spinner("Traitement de votre décision…"):
            try:
                run = ss.assistant.resume(decision == "approve", ss.pending["content_hash"], profile.user_id)
                ss.messages[ss.pending["msg_index"]]["maintenance"] = run.maintenance      # la carte du brouillon affiche le résultat
                reply = {"role": "assistant", "text": run.answer, "sources": [(n, h.as_dict()) for n, h in run.sources],
                         "cited": run.cited, "steps": run.steps}
            except Exception as exc:
                log.exception("Échec de la validation")
                reply = {"role": "assistant", "text": UNAVAILABLE + "\n\n" + diagnose(exc), "sources": [], "cited": [], "steps": []}
        ss.pending = None
        ss.messages.append(reply)
        st.rerun()

prompt = st.chat_input("Validez ou refusez le brouillon de ticket pour continuer…" if ss.pending
                       else "Posez votre question ou joignez une photo…", accept_file=True,
                       file_type=["png", "jpg", "jpeg", "webp"], disabled=not ready or bool(ss.pending))
queued = ss.pop("queued", None)
text, files = (queued, []) if queued else ((prompt.text or "").strip(), list(prompt.files)) if prompt else ("", [])

if text or files:
    hero.empty()
    photo = None
    if files:
        try:
            photo = uploads.save_photo(files[0].getvalue())
        except uploads.UploadError as exc:
            st.error(str(exc))
            st.stop()
    user_msg = {"role": "user", "text": text, "image": photo}
    ss.messages.append(user_msg)
    with st.chat_message("user", avatar=ui.USER_AVATAR):
        render_message(user_msg)

    with st.chat_message("assistant", avatar=ui.ASSISTANT_AVATAR):
        box = st.status("Recherche dans la documentation…", expanded=False)
        try:
            if ss.assistant is None:
                ss.assistant = services.new_assistant(lambda: ss["scope"]["ids"] or None, ss.thread, profile, vehicle)

            def on_step(step: dict) -> None:
                if step["kind"] == "action":
                    box.update(label=STEP_LABELS.get(step["name"], "Recherche…"))
                elif step["kind"] == "observation":
                    box.update(label="Analyse des résultats…")

            run = ss.assistant.ask(text, photo, on_step=on_step)
            box.update(label="Brouillon à valider" if run.pending else "Réponse prête", state="complete")
            default = ("J'ai préparé un brouillon de ticket. Relisez-le ci-dessous : rien n'est créé tant que vous ne l'avez pas approuvé."
                       if run.pending else "Je n'ai pas pu formuler de réponse. Reformulez votre question.")
            reply = {"role": "assistant", "text": run.answer or default, "sources": [(n, h.as_dict()) for n, h in run.sources],
                     "cited": run.cited, "steps": run.steps, "maintenance": run.maintenance}
            if run.pending:
                ss.pending = {**run.pending, "msg_index": len(ss.messages)}
        except Exception as exc:
            log.exception("Échec de la question")       # détail complet dans le terminal où tourne Streamlit
            box.update(label="Service indisponible", state="error")
            reply = {"role": "assistant", "text": UNAVAILABLE + "\n\n" + diagnose(exc), "sources": [], "cited": [], "steps": []}
        ss.messages.append(reply)
        render_message(reply)
    if ss.pending:
        st.rerun()          # affiche les boutons d'approbation sous le brouillon

st.markdown('<div class="md-foot">Les réponses s\'appuient uniquement sur la documentation sélectionnée et ne remplacent pas '
            'l\'avis d\'un technicien habilité. Vérifiez toujours les consignes de sécurité officielles.</div>', unsafe_allow_html=True)
