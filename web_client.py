"""MaintiDoc — client web. Il ne contient ni index, ni secret, ni accès à la base : il parle uniquement à l'API.

  MAINTIDOC_API_URL=http://localhost:8000 streamlit run web_client.py --server.port 8502

Connexion par identifiant + mot de passe (comptes créés avec scripts/admin.py). Le jeton de session reste dans la session
du navigateur (jamais dans l'URL) ; fermer l'onglet ou se reconnecter ailleurs n'ouvre pas la session d'un autre utilisateur.
"""
import os

import httpx
import streamlit as st

from maintidoc import ui

API = os.environ.get("MAINTIDOC_API_URL", "http://localhost:8000").rstrip("/")
st.set_page_config(page_title="MaintiDoc", page_icon="🔧", layout="wide", initial_sidebar_state="expanded")
st.markdown(ui.CSS, unsafe_allow_html=True)
ss = st.session_state
ss.setdefault("token", None)
ss.setdefault("messages", [])
ss.setdefault("pending", None)       # {"digest": ..., "msg_index": ...}
ss.setdefault("me", None)
ROLES = {"technician": "Technicien", "admin": "Chef d'atelier", "viewer": "Consultation seule"}
SUGGESTIONS = ["Que signifie ce voyant et est-ce déjà arrivé sur ce véhicule ?", "Quels tickets sont ouverts sur ce véhicule ?",
               "Prépare un ticket pour le dernier problème signalé"]


class ApiError(Exception):
    def __init__(self, status: int, detail: str):
        super().__init__(detail)
        self.status, self.detail = status, detail


def call(method: str, path: str, **kw) -> dict:
    headers = {"Authorization": f"Bearer {ss.token}"} if ss.token else {}
    try:
        r = httpx.request(method, API + path, headers=headers, timeout=240, **kw)
    except httpx.HTTPError:
        raise ApiError(0, "Le service MaintiDoc est injoignable. Réessayez dans un instant.") from None
    try:
        body = r.json()
    except ValueError:
        body = {}
    if r.status_code == 401 and ss.token:          # session expirée ou révoquée
        ss.token, ss.me, ss.messages, ss.pending = None, None, [], None
        raise ApiError(401, "Session expirée : reconnectez-vous.")
    if r.status_code != 200:
        detail = body.get("detail") if isinstance(body.get("detail"), str) else "Erreur de service."
        raise ApiError(r.status_code, detail)
    return body


def login_page() -> None:
    _, mid, _ = st.columns([1, 1.2, 1])
    with mid:
        st.markdown(f'<div class="md-side-brand" style="justify-content:center;margin-top:12vh">{ui.LOGO.format(s=44)}'
                    '<span style="font-size:1.6rem">MaintiDoc</span></div>', unsafe_allow_html=True)
        st.markdown('<div class="md-notice" style="text-align:center">Assistant documentaire de maintenance — '
                    'connexion réservée au personnel autorisé.</div>', unsafe_allow_html=True)
        with st.form("login", clear_on_submit=False):
            user = st.text_input("Identifiant", autocomplete="username")
            pw = st.text_input("Mot de passe", type="password", autocomplete="current-password")
            if st.form_submit_button("Se connecter", type="primary", use_container_width=True):
                try:
                    res = call("POST", "/v1/auth/login", json={"user_id": user.strip(), "password": pw})
                    ss.token = res["token"]
                    ss.me = call("GET", "/v1/me")
                    st.rerun()
                except ApiError as exc:
                    st.error(exc.detail)


def render_reply(m: dict) -> None:
    st.markdown(m["text"])
    maint = m.get("maintenance") or {}
    if maint.get("history"):
        with st.expander(f"Historique du véhicule ({len(maint['history'])} interventions)"):
            for h in maint["history"]:
                st.markdown(f"**{h['date']}** · {h['technician']} — {h['summary']}")
    if maint.get("tickets"):
        with st.expander(f"Tickets ouverts ({len(maint['tickets'])})"):
            for t in maint["tickets"]:
                st.markdown(f"**{t['id']}** · {t['title']} — _{t['created_at'][:10]}_")
    if maint.get("draft"):
        st.markdown(ui.draft_card_html(maint["draft"], maint.get("outcome", ""), maint.get("ticket")), unsafe_allow_html=True)
    cited = [c for c in m.get("citations", []) if c["cited"]]
    if cited:
        st.markdown('<div class="md-src-title">Sources citées</div>', unsafe_allow_html=True)
        st.markdown("  \n".join(f"**[{c['n']}]** {c['document']} — page {c['page']}" for c in cited))
    elif m.get("citations"):
        with st.expander(f"Passages consultés ({len(m['citations'])})"):
            st.markdown("  \n".join(f"**[{c['n']}]** {c['document']} — page {c['page']}" for c in m["citations"]))


def to_message(res: dict) -> dict:
    default = ("J'ai préparé un brouillon de ticket. Relisez-le ci-dessous : rien n'est créé tant que vous ne l'avez pas approuvé."
               if res.get("pending") else "Je n'ai pas pu formuler de réponse. Reformulez votre question.")
    return {"role": "assistant", "text": res["reply"] or default,
            "citations": res.get("citations", []), "maintenance": res.get("maintenance")}


def app_page() -> None:
    me = ss.me
    with st.sidebar:
        st.markdown(f'<div class="md-side-brand">{ui.LOGO.format(s=30)}<span>MaintiDoc</span></div>', unsafe_allow_html=True)
        st.markdown(f"**{me['display']}**  \n{ROLES.get(me['role'], me['role'])}")
        st.markdown('<div class="md-label">Véhicule</div>', unsafe_allow_html=True)
        try:
            fleet = {v["id"]: v["name"] for v in call("GET", "/v1/vehicles")["vehicles"]}
        except ApiError as exc:
            st.error(exc.detail)
            return
        current = call("GET", "/v1/me")["vehicle"]
        options = [None, *fleet]
        choice = st.selectbox("Véhicule", options, index=options.index(current) if current in options else 0,
                              label_visibility="collapsed", disabled=bool(ss.pending),
                              format_func=lambda v: "Aucun véhicule" if v is None else f"{v} · {fleet[v]}")
        if choice != current:
            try:
                call("POST", "/v1/vehicle", json={"equipment_id": choice})
                ss.messages = []
                st.rerun()
            except ApiError as exc:
                st.error(exc.detail)
        if me["role"] == "viewer" and choice:
            st.caption("Consultation seule : la création de ticket n'est pas autorisée pour ce profil.")
        if st.button("Nouvelle conversation", use_container_width=True, disabled=bool(ss.pending)):
            try:
                call("POST", "/v1/new")
                ss.messages = []
                st.rerun()
            except ApiError as exc:
                st.error(exc.detail)
        st.markdown('<div class="md-label">Compte</div>', unsafe_allow_html=True)
        if st.button("Lier mon Telegram", use_container_width=True):
            try:
                code = call("POST", "/v1/me/link-code")["code"]
                st.info(f"Envoyez au bot dans les 15 minutes :\n\n`/link {code}`")
            except ApiError as exc:
                st.error(exc.detail)
        if st.button("Se déconnecter", use_container_width=True):
            ss.token, ss.me, ss.messages, ss.pending = None, None, [], None
            st.rerun()
        if st.button("Déconnecter tous mes appareils", use_container_width=True):
            try:
                call("POST", "/v1/auth/logout-all")
            except ApiError:
                pass
            ss.token, ss.me, ss.messages, ss.pending = None, None, [], None
            st.rerun()

    vehicle = call("GET", "/v1/me")["vehicle"]
    st.markdown(f'<div class="md-topbar"><div class="md-brand">{ui.LOGO.format(s=38)}<div><div class="name">MaintiDoc</div>'
                '<div class="tag">Assistant documentaire de maintenance</div></div></div></div>', unsafe_allow_html=True)
    if vehicle:
        st.markdown(ui.vehicle_html(vehicle, fleet.get(vehicle, ""), me["display"]), unsafe_allow_html=True)
    if not ss.messages:
        st.markdown('<div class="md-hero"><h2>Posez une question sur votre documentation</h2>'
                    '<p>Décrivez un symptôme, interrogez un tableau de valeurs, ou joignez la photo d\'un tableau de bord : '
                    'chaque réponse indique les pages de la documentation qui la justifient.</p></div>', unsafe_allow_html=True)
        if vehicle and me["role"] != "viewer":
            for col, s in zip(st.columns(len(SUGGESTIONS)), SUGGESTIONS):
                if col.button(s, key=f"sg_{s}"):
                    ss["queued"] = s
                    st.rerun()
    for m in ss.messages:
        with st.chat_message(m["role"], avatar=ui.USER_AVATAR if m["role"] == "user" else ui.ASSISTANT_AVATAR):
            if m["role"] == "user":
                if m.get("image"):
                    st.image(m["image"], width=260)
                st.markdown(m["text"] or "_Photo envoyée_")
            else:
                render_reply(m)

    if ss.pending:
        st.markdown('<div class="md-notice">Un brouillon de ticket attend votre décision. Le ticket créé sera exactement le '
                    'contenu affiché ci-dessus, et seulement si vous l\'approuvez.</div>', unsafe_allow_html=True)
        a, b, _ = st.columns([1.3, 1, 3])
        decision = "approve" if a.button("Approuver et créer le ticket", type="primary") else ("cancel" if b.button("Refuser") else None)
        if decision:
            try:
                with st.spinner("Traitement de votre décision…"):
                    res = (call("POST", "/v1/tickets/approve", json={"digest": ss.pending["digest"]}) if decision == "approve"
                           else call("POST", "/v1/tickets/cancel"))
                ss.messages[ss.pending["msg_index"]]["maintenance"] = res.get("maintenance")      # la carte affiche le résultat
                ss.messages.append(to_message(res))
                ss.pending = None
            except ApiError as exc:
                if exc.status == 409:        # le brouillon n'existe plus côté serveur (expiré, redémarrage…)
                    ss.pending = None
                st.error(exc.detail)
                return
            st.rerun()

    prompt = st.chat_input("Validez ou refusez le brouillon de ticket pour continuer…" if ss.pending
                           else "Posez votre question ou joignez une photo…", accept_file=True,
                           file_type=["png", "jpg", "jpeg", "webp"], disabled=bool(ss.pending))
    queued = ss.pop("queued", None)
    text, files = (queued, []) if queued else ((prompt.text or "").strip(), list(prompt.files)) if prompt else ("", [])
    if not (text or files):
        return
    photo = files[0] if files else None
    user_msg = {"role": "user", "text": text, "image": photo.getvalue() if photo else None}
    ss.messages.append(user_msg)
    with st.chat_message("user", avatar=ui.USER_AVATAR):
        if user_msg["image"]:
            st.image(user_msg["image"], width=260)
        st.markdown(text or "_Photo envoyée_")
    with st.chat_message("assistant", avatar=ui.ASSISTANT_AVATAR):
        with st.status("Recherche dans la documentation…", expanded=False) as box:
            try:
                res = call("POST", "/v1/ask", data={"text": text},
                           files={"image": (photo.name, photo.getvalue(), photo.type)} if photo else None)
                box.update(label="Brouillon à valider" if res.get("pending") else "Réponse prête", state="complete")
                reply = to_message(res)
                if res.get("pending"):
                    ss.pending = {"digest": res["pending"]["digest"], "msg_index": len(ss.messages)}
            except ApiError as exc:
                box.update(label="Demande impossible", state="error")
                reply = {"role": "assistant", "text": f"⚠️ {exc.detail}", "citations": []}
        render_reply(reply)
    ss.messages.append(reply)
    if ss.pending or ss.token is None:
        st.rerun()


if ss.token and ss.me:
    app_page()
else:
    login_page()
st.markdown('<div class="md-foot">Les réponses s\'appuient uniquement sur la documentation indexée et ne remplacent pas '
            'l\'avis d\'un technicien habilité. Vérifiez toujours les consignes de sécurité officielles.</div>', unsafe_allow_html=True)
