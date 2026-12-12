"""API FastAPI de MaintiDoc (Étape 4).

Deux façons de s'authentifier, résolues CÔTÉ SERVEUR (le client n'envoie jamais de droits) :
  - client web : `Authorization: Bearer <jeton de session>` obtenu par /v1/auth/login (mot de passe) ;
  - bot de messagerie : clé de service `X-Service-Key` + `X-Channel` + `X-External-Id` (compte Telegram lié à un utilisateur).
Rôle et véhicules autorisés sont relus en base à CHAQUE requête : un compte désactivé perd ses droits immédiatement.
L'API ne fait jamais confiance à un identifiant de véhicule ou de fichier fourni par le client sans le contrôler.
"""
from __future__ import annotations

import hmac
import logging
import re
import threading
import time
from collections import defaultdict, deque
from functools import partial
from typing import Callable, Optional

import anyio
from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from ..accounts import CHANNELS, Accounts, AccountError
from ..colab_client import ServiceUnavailable
from ..maintenance.client import MCPCallError, MaintenanceClient
from ..maintenance.security import AuthError, issue_access_token, issue_session_token, verify_session_token
from ..maintenance.server import EQUIPMENT_RE
from ..maintenance.store import Store
from ..profiles import Profile
from ..uploads import MAX_IMAGE_BYTES, UploadError, save_photo
from .conversations import Conversations

log = logging.getLogger("maintidoc.api")
MAX_TEXT = 2000
MAX_BODY = MAX_IMAGE_BYTES + 512 * 1024
SESSION_TTL_S = 8 * 3600
_CTRL = re.compile(r"[\x00-\x08\x0b-\x1f\x7f]")


def clean_text(text: str | None) -> str:
    """Supprime les caractères de contrôle, normalise les espaces et borne la longueur."""
    return re.sub(r"[ \t]+", " ", _CTRL.sub(" ", text or "")).strip()[:MAX_TEXT]


class Limiter:
    """Fenêtre glissante par clé (mémoire du processus)."""

    def __init__(self, limit: int, window_s: float, clock: Callable[[], float] = time.time):
        self.limit, self.window, self.clock = limit, window_s, clock
        self.hits: dict[str, deque] = defaultdict(deque)
        self.lock = threading.Lock()

    def check(self, key: str) -> bool:
        now = self.clock()
        with self.lock:
            q = self.hits[key]
            while q and now - q[0] > self.window:
                q.popleft()
            if len(q) >= self.limit:
                return False
            q.append(now)
            return True

    def count(self, key: str) -> int:
        now = self.clock()
        with self.lock:
            q = self.hits[key]
            while q and now - q[0] > self.window:
                q.popleft()
            return len(q)


class LoginIn(BaseModel):
    user_id: str = Field(min_length=1, max_length=64)
    password: str = Field(min_length=1, max_length=200)


class LinkIn(BaseModel):
    channel: str = Field(max_length=20)
    external_id: str = Field(min_length=1, max_length=64)
    code: str = Field(min_length=6, max_length=64)


class VehicleIn(BaseModel):
    equipment_id: Optional[str] = Field(default=None, max_length=40)


class DecisionIn(BaseModel):
    digest: str = Field(min_length=8, max_length=64, pattern=r"^[0-9a-f]+$")


class Caller:
    """Appelant authentifié : profil relu en base + canal."""

    def __init__(self, profile: Profile, channel: str):
        self.profile, self.channel = profile, channel


def create_app(*, accounts: Accounts, maintenance_store: Store, conversations: Conversations, secret: str,
               service_key: str = "", rate_per_min: int = 40, ask_per_min: int = 10, clock: Callable[[], float] = time.time,
               status: Callable[[], dict] | None = None) -> FastAPI:
    app = FastAPI(title="MaintiDoc API", version="3.0", docs_url=None, redoc_url=None, openapi_url=None)  # pas de doc exposée
    general, asks = Limiter(rate_per_min, 60, clock), Limiter(ask_per_min, 60, clock)
    logins, link_fails = Limiter(20, 60, clock), Limiter(5, 600, clock)

    # ------------------------------------------------------------------ garde-fous globaux
    @app.middleware("http")
    async def guards(request: Request, call_next):
        try:
            if int(request.headers.get("content-length") or 0) > MAX_BODY:
                return JSONResponse({"detail": "Requête trop volumineuse."}, status_code=413)
        except ValueError:
            return JSONResponse({"detail": "Requête invalide."}, status_code=400)
        response = await call_next(request)
        response.headers["Cache-Control"] = "no-store"
        response.headers["X-Content-Type-Options"] = "nosniff"
        return response

    # ------------------------------------------------------------------ authentification
    def service_ok(key: str) -> bool:
        return bool(service_key) and hmac.compare_digest(key.encode(), service_key.encode())

    def caller(authorization: str = Header(default=""), x_service_key: str = Header(default=""),
               x_channel: str = Header(default=""), x_external_id: str = Header(default="")) -> Caller:
        if authorization.lower().startswith("bearer "):
            try:
                user_id, version = verify_session_token(secret, authorization[7:].strip())
            except (AuthError, KeyError, ValueError):
                raise HTTPException(401, "Session invalide ou expirée : reconnectez-vous.") from None
            profile, channel = accounts.session_user(user_id, version), "web"
            if profile is None:
                raise HTTPException(401, "Session révoquée : reconnectez-vous.")
        elif x_service_key:
            if not service_ok(x_service_key):
                raise HTTPException(401, "Clé de service invalide.")
            if x_channel not in CHANNELS or x_channel == "web" or not x_external_id or len(x_external_id) > 64:
                raise HTTPException(400, "Identité de canal manquante.")
            profile, channel = accounts.resolve(x_channel, x_external_id), x_channel
            if profile is None:
                raise HTTPException(403, "Compte non lié : demandez un code de liaison puis envoyez /link CODE.")
        else:
            raise HTTPException(401, "Authentification requise.")
        if not general.check(profile.user_id):
            raise HTTPException(429, "Trop de requêtes : patientez une minute.")
        return Caller(profile, channel)

    def check_equipment(profile: Profile, equipment_id: str) -> str:
        """Format valide ET dans le périmètre du profil (la même règle est revérifiée par le serveur MCP)."""
        if not EQUIPMENT_RE.match(equipment_id or ""):
            raise HTTPException(422, "Identifiant de véhicule invalide.")
        if not profile.principal.can_read(equipment_id) or not maintenance_store.equipment_exists(equipment_id):
            raise HTTPException(403, "Véhicule inconnu ou hors de votre périmètre.")
        return equipment_id

    def mcp(profile: Profile) -> MaintenanceClient:
        from ..config import MAINTENANCE_DB
        token = issue_access_token(secret, profile.principal, ttl_s=300)
        return MaintenanceClient(secret=secret, access_token=token, db_path=str(MAINTENANCE_DB))

    async def blocking(fn, *args, **kw):
        return await anyio.to_thread.run_sync(partial(fn, *args, **kw))

    def present(run) -> dict:
        out = {"reply": run.answer, "maintenance": run.maintenance,
               "citations": [{"n": n, "document": h.doc, "page": h.page, "cited": n in run.cited} for n, h in run.sources],
               "pending": None}
        if run.pending:
            d = run.pending["draft"]
            out["pending"] = {"draft": d, "digest": run.pending["content_hash"][:12], "expires_in_s": run.pending["expires_in_s"]}
        return out

    def failure(exc: Exception) -> HTTPException:
        if isinstance(exc, ServiceUnavailable):
            return HTTPException(503, "Le service de génération est momentanément indisponible. Réessayez plus tard.")
        if isinstance(exc, ValueError):          # refus métier de l'assistant (ex. brouillon en attente)
            return HTTPException(409, str(exc))
        log.exception("échec de traitement")
        return HTTPException(500, "Erreur interne du service.")

    # ------------------------------------------------------------------ routes publiques
    @app.get("/health")
    def health() -> dict:
        return {"status": "ok", **(status() if status else {})}

    @app.post("/v1/auth/login")
    def login(body: LoginIn) -> dict:
        if not logins.check("all"):
            raise HTTPException(429, "Trop de tentatives de connexion : patientez une minute.")
        try:
            profile, version = accounts.login(body.user_id.strip(), body.password)
        except AccountError as exc:
            accounts.log_event(body.user_id.strip()[:64], "web", "login_failed")
            raise HTTPException(401 if "verrouillé" not in str(exc) else 429, str(exc)) from None
        accounts.log_event(profile.user_id, "web", "login")
        return {"token": issue_session_token(secret, profile.user_id, version, SESSION_TTL_S), "expires_in_s": SESSION_TTL_S,
                "user": {"user_id": profile.user_id, "display": profile.display, "role": profile.role}}

    @app.post("/v1/link")
    def link(body: LinkIn, x_service_key: str = Header(default="")) -> dict:
        if not service_ok(x_service_key):
            raise HTTPException(401, "Clé de service invalide.")
        key = f"{body.channel}:{body.external_id}"
        if link_fails.count(key) >= 5:
            raise HTTPException(429, "Trop d'essais : patientez dix minutes.")
        user_id = accounts.link(body.channel, body.external_id, body.code)
        if user_id is None:      # même réponse pour un code inconnu, expiré ou déjà utilisé
            link_fails.check(key)
            accounts.log_event("-", body.channel, "link_failed")
            raise HTTPException(403, "Code invalide ou expiré.")
        accounts.log_event(user_id, body.channel, "link")
        return {"user_id": user_id}

    # ------------------------------------------------------------------ routes authentifiées
    @app.get("/v1/me")
    def me(c: Caller = Depends(caller)) -> dict:
        conv = conversations.peek(c.profile.user_id)
        p = c.profile
        return {"user_id": p.user_id, "display": p.display, "role": p.role, "equipments": list(p.equipments),
                "vehicle": conv.equipment_id if conv else None, "channel": c.channel,
                "can_create_ticket": p.role in ("technician", "admin")}

    @app.get("/v1/vehicles")
    def vehicles(c: Caller = Depends(caller)) -> dict:
        return {"vehicles": maintenance_store.equipments(c.profile.equipments)}

    @app.post("/v1/vehicle")
    def set_vehicle(body: VehicleIn, c: Caller = Depends(caller)) -> dict:
        eq = check_equipment(c.profile, body.equipment_id) if body.equipment_id else None
        conv = conversations.peek(c.profile.user_id)
        if conv and conv.assistant.bench.pending:
            raise HTTPException(409, "Un brouillon de ticket attend votre décision : approuvez-le ou refusez-le d'abord.")
        conversations.reset(c.profile.user_id)
        conversations.get(c.profile, eq)
        return {"vehicle": eq}

    @app.post("/v1/new")
    def new_conversation(c: Caller = Depends(caller)) -> dict:
        conv = conversations.peek(c.profile.user_id)
        eq = conv.equipment_id if conv else None
        conversations.reset(c.profile.user_id)
        conversations.get(c.profile, eq)
        return {"vehicle": eq}

    @app.post("/v1/me/link-code")
    def my_link_code(c: Caller = Depends(caller)) -> dict:
        """Code Telegram pour SOI-MÊME : exige une session web (mot de passe), pas un compte de messagerie."""
        if c.channel != "web":
            raise HTTPException(403, "Demandez ce code depuis le client web.")
        accounts.log_event(c.profile.user_id, "web", "link_code")
        return {"code": accounts.create_link_code(c.profile.user_id), "expires_in_s": 900}

    @app.post("/v1/auth/logout-all")
    def logout_all(c: Caller = Depends(caller)) -> dict:
        if c.channel != "web":
            raise HTTPException(403, "Action réservée au client web.")
        accounts.revoke_sessions(c.profile.user_id)
        accounts.log_event(c.profile.user_id, "web", "logout_all")
        return {"ok": True}

    @app.post("/v1/ask")
    async def ask(text: str = Form(default=""), equipment_id: str = Form(default=""),
                  image: UploadFile | None = File(default=None), c: Caller = Depends(caller)) -> dict:
        text = clean_text(text)
        photo = None
        if image is not None:
            data = await image.read(MAX_IMAGE_BYTES + 1)
            try:
                photo = save_photo(data)
            except UploadError as exc:
                raise HTTPException(415 if "Format" in str(exc) or "invalide" in str(exc) else 413, str(exc)) from None
        if not text and not photo:
            raise HTTPException(422, "Envoyez une question ou une photo.")
        if not asks.check(c.profile.user_id):
            raise HTTPException(429, "Trop de questions : patientez une minute.")
        prev = conversations.peek(c.profile.user_id)
        eq = check_equipment(c.profile, equipment_id) if equipment_id else (prev.equipment_id if prev else None)
        conv = conversations.get(c.profile, eq)
        if not conv.lock.acquire(blocking=False):
            raise HTTPException(429, "Une demande est déjà en cours de traitement.")
        try:
            accounts.log_event(c.profile.user_id, c.channel, "ask", f"vehicle={eq or '-'} photo={bool(photo)}")
            run = await blocking(conv.assistant.ask, text, photo)
        except Exception as exc:
            raise failure(exc) from None
        finally:
            conv.lock.release()
        return present(run)

    async def decide(c: Caller, approve: bool, digest: str | None) -> dict:
        conv = conversations.peek(c.profile.user_id)
        if conv is None or not conv.assistant.bench.pending:
            raise HTTPException(409, "Aucun brouillon en attente de validation.")
        full = conv.assistant.bench.draft.digest
        if approve and not (digest and full.startswith(digest)):
            raise HTTPException(409, "Ce n'est plus le brouillon affiché : relisez-le avant d'approuver.")
        if not conv.lock.acquire(blocking=False):
            raise HTTPException(429, "Une demande est déjà en cours de traitement.")
        try:
            accounts.log_event(c.profile.user_id, c.channel, "ticket_approve" if approve else "ticket_cancel", f"digest={full[:12]}")
            run = await blocking(conv.assistant.resume, approve, full, c.profile.user_id)
        except Exception as exc:
            raise failure(exc) from None
        finally:
            conv.lock.release()
        return present(run)

    @app.post("/v1/tickets/approve")
    async def approve(body: DecisionIn, c: Caller = Depends(caller)) -> dict:
        return await decide(c, True, body.digest)

    @app.post("/v1/tickets/cancel")
    async def cancel(c: Caller = Depends(caller)) -> dict:
        return await decide(c, False, None)

    async def read_maintenance(c: Caller, equipment_id: str, what: str) -> dict:
        eq = check_equipment(c.profile, equipment_id)
        client = mcp(c.profile)
        fn = client.get_equipment_history if what == "history" else client.get_open_tickets
        try:
            return await blocking(fn, eq)
        except MCPCallError as exc:
            raise HTTPException(429 if "Trop d'appels" in str(exc) else 403, str(exc)) from None

    @app.get("/v1/equipment/{equipment_id}/history")
    async def history(equipment_id: str, c: Caller = Depends(caller)) -> dict:
        return await read_maintenance(c, equipment_id, "history")

    @app.get("/v1/equipment/{equipment_id}/tickets")
    async def tickets(equipment_id: str, c: Caller = Depends(caller)) -> dict:
        return await read_maintenance(c, equipment_id, "tickets")

    return app
