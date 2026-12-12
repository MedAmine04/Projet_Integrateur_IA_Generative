"""Identités, autorisations et jetons d'approbation (Étape 3, L3.5).

Principes :
- l'identité de l'appelant vient du TRANSPORT (jeton d'accès signé fourni au processus serveur), jamais d'un argument
  d'outil que le LLM pourrait inventer ;
- un jeton d'approbation est signé (HMAC-SHA256) avec un secret que seul le backend et le serveur MCP connaissent ;
  il lie l'utilisateur, l'équipement, le titre et la description EXACTS, une expiration et un identifiant unique ;
- toute modification d'un seul caractère du brouillon invalide le jeton.
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import time
import uuid
from dataclasses import dataclass, field

ROLES = ("viewer", "technician", "admin")
APPROVAL_TTL_S = 600


class AuthError(Exception):
    """Accès refusé (identité, rôle, périmètre ou jeton invalide)."""


@dataclass(frozen=True)
class Principal:
    user_id: str
    role: str = "viewer"
    equipments: tuple[str, ...] = field(default_factory=tuple)   # périmètre ; ("*",) = tout

    def can_read(self, equipment_id: str) -> bool:
        return self.role in ROLES and ("*" in self.equipments or equipment_id in self.equipments)

    def can_create_ticket(self, equipment_id: str) -> bool:
        return self.role in ("technician", "admin") and self.can_read(equipment_id)


def _b64(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).decode().rstrip("=")


def _unb64(text: str) -> bytes:
    return base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))


def _sign(secret: str, payload: bytes) -> str:
    return _b64(hmac.new(secret.encode(), payload, hashlib.sha256).digest())


def _pack(secret: str, claims: dict) -> str:
    payload = json.dumps(claims, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
    return f"{_b64(payload)}.{_sign(secret, payload)}"


def _unpack(secret: str, token: str) -> dict:
    try:
        body, sig = token.split(".", 1)
        payload = _unb64(body)
    except Exception as exc:
        raise AuthError("jeton mal formé") from exc
    if not hmac.compare_digest(sig, _sign(secret, payload)):
        raise AuthError("signature invalide")
    return json.loads(payload)


# --------------------------------------------------------------------- jeton d'accès (identité)
def issue_access_token(secret: str, principal: Principal, ttl_s: int = 3600) -> str:
    return _pack(secret, {"typ": "access", "sub": principal.user_id, "role": principal.role,
                          "eq": list(principal.equipments), "exp": int(time.time()) + ttl_s})


def principal_from_token(secret: str, token: str) -> Principal:
    claims = _unpack(secret, token)
    if claims.get("typ") != "access":
        raise AuthError("type de jeton inattendu")
    if claims["exp"] < time.time():
        raise AuthError("jeton d'accès expiré")
    return Principal(claims["sub"], claims["role"], tuple(claims["eq"]))


# --------------------------------------------------------------------- jeton d'approbation
def content_hash(equipment_id: str, title: str, description: str) -> str:
    """Empreinte du contenu EXACT montré à l'utilisateur (c'est elle qu'il approuve)."""
    blob = json.dumps([equipment_id, title, description], ensure_ascii=False, separators=(",", ":")).encode()
    return hashlib.sha256(blob).hexdigest()


def issue_approval_token(secret: str, user_id: str, equipment_id: str, title: str, description: str,
                         ttl_s: int = APPROVAL_TTL_S) -> str:
    return _pack(secret, {"typ": "approval", "sub": user_id, "ch": content_hash(equipment_id, title, description),
                          "jti": uuid.uuid4().hex, "exp": int(time.time()) + ttl_s})


def verify_approval_token(secret: str, token: str, user_id: str, equipment_id: str, title: str, description: str) -> dict:
    """Retourne les claims si le jeton correspond exactement à cet utilisateur et à ce contenu."""
    claims = _unpack(secret, token)
    if claims.get("typ") != "approval":
        raise AuthError("type de jeton inattendu")
    if claims["exp"] < time.time():
        raise AuthError("approbation expirée")
    if claims["sub"] != user_id:
        raise AuthError("approbation émise pour un autre utilisateur")
    if not hmac.compare_digest(claims["ch"], content_hash(equipment_id, title, description)):
        raise AuthError("le contenu du ticket diffère de celui qui a été approuvé")
    return claims


# --------------------------------------------------------------------- jeton de session (client web)
def issue_session_token(secret: str, user_id: str, version: int, ttl_s: int = 8 * 3600) -> str:
    """Session du client web. `version` est celle du compte : changer le mot de passe la fait avancer et révoque les sessions."""
    return _pack(secret, {"typ": "session", "sub": user_id, "ver": version, "exp": int(time.time()) + ttl_s})


def verify_session_token(secret: str, token: str) -> tuple[str, int]:
    claims = _unpack(secret, token)
    if claims.get("typ") != "session":
        raise AuthError("type de jeton inattendu")
    if claims["exp"] < time.time():
        raise AuthError("session expirée")
    return claims["sub"], int(claims["ver"])
