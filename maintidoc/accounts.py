"""Comptes applicatifs (Étape 4) : mots de passe, sessions révocables, liaison des comptes de messagerie.

- Un compte Telegram n'a AUCUN droit par lui-même : il doit être lié à un utilisateur par un code à usage unique
  créé par un administrateur (15 min). Rôle et véhicules autorisés sont relus ICI, en base, à chaque requête.
- Mot de passe : bcrypt (jamais en clair), 10 à 72 octets ; 5 échecs → verrouillage de 5 minutes.
- Un changement de mot de passe, la désactivation ou la suppression d'un compte invalident les sessions existantes.
"""
from __future__ import annotations

import hashlib
import json
import secrets
import time

import bcrypt

from .maintenance.security import Principal
from .maintenance.store import Store
from .profiles import PROFILES, Profile

CODE_TTL_S = 900
CHANNELS = ("telegram", "web")
MAX_FAILS, LOCK_S = 5, 300
MIN_PASSWORD, MAX_PASSWORD_BYTES = 10, 72
_DUMMY = bcrypt.hashpw(b"dummy-password", bcrypt.gensalt(rounds=10))    # égalise le temps de réponse (compte inconnu)

SCHEMA = """
CREATE TABLE IF NOT EXISTS users (user_id TEXT PRIMARY KEY, display TEXT NOT NULL, role TEXT NOT NULL,
    equipments TEXT NOT NULL, active INTEGER DEFAULT 1, pw_hash TEXT, token_version INTEGER DEFAULT 1,
    fails INTEGER DEFAULT 0, locked_until REAL DEFAULT 0);
CREATE TABLE IF NOT EXISTS identities (channel TEXT, external_id TEXT, user_id TEXT NOT NULL, PRIMARY KEY (channel, external_id));
CREATE TABLE IF NOT EXISTS link_codes (code_hash TEXT PRIMARY KEY, user_id TEXT NOT NULL, expires REAL NOT NULL, used INTEGER DEFAULT 0);
CREATE TABLE IF NOT EXISTS events (id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT DEFAULT CURRENT_TIMESTAMP,
    user_id TEXT, channel TEXT, action TEXT, detail TEXT);
"""


def _h(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


class AccountError(ValueError):
    """Refus affichable à l'utilisateur."""


class Accounts:
    def __init__(self, store: Store, seed: bool = True, clock=time.time):
        self.db, self.lock, self.clock = store.db, store.lock, clock
        with self.lock, self.db:
            self.db.executescript(SCHEMA)
        if seed and not self.db.execute("SELECT 1 FROM users LIMIT 1").fetchone():
            for p in PROFILES.values():           # comptes de démonstration : aucun mot de passe tant qu'un admin n'en définit pas
                self.add_user(p.user_id, p.display, p.role, list(p.equipments))

    # ------------------------------------------------------------------ utilisateurs
    def add_user(self, user_id: str, display: str, role: str, equipments: list[str]) -> None:
        if role not in ("viewer", "technician", "admin"):
            raise AccountError("Rôle inconnu.")
        with self.lock, self.db:
            self.db.execute("INSERT INTO users (user_id,display,role,equipments) VALUES (?,?,?,?) "
                            "ON CONFLICT(user_id) DO UPDATE SET display=excluded.display, role=excluded.role, "
                            "equipments=excluded.equipments, token_version=token_version+1",
                            (user_id, display, role, json.dumps(equipments)))

    def profile(self, user_id: str) -> Profile | None:
        row = self.db.execute("SELECT * FROM users WHERE user_id=? AND active=1", (user_id,)).fetchone()
        return Profile(row["user_id"], row["display"], row["role"], tuple(json.loads(row["equipments"]))) if row else None

    def principal(self, user_id: str) -> Principal | None:
        p = self.profile(user_id)
        return p.principal if p else None

    def users(self) -> list[dict]:
        return [dict(r) | {"has_password": bool(r["pw_hash"])} for r in
                self.db.execute("SELECT user_id,display,role,equipments,active,pw_hash FROM users ORDER BY user_id")]

    def set_active(self, user_id: str, active: bool) -> None:
        with self.lock, self.db:
            self.db.execute("UPDATE users SET active=?, token_version=token_version+1 WHERE user_id=?", (int(active), user_id))

    # ------------------------------------------------------------------ mot de passe / sessions web
    def set_password(self, user_id: str, password: str) -> None:
        raw = password.encode()
        if len(password) < MIN_PASSWORD or len(raw) > MAX_PASSWORD_BYTES:
            raise AccountError(f"Mot de passe : {MIN_PASSWORD} caractères minimum, {MAX_PASSWORD_BYTES} octets maximum.")
        if not self.db.execute("SELECT 1 FROM users WHERE user_id=?", (user_id,)).fetchone():
            raise AccountError("Utilisateur inconnu.")
        hashed = bcrypt.hashpw(raw, bcrypt.gensalt(rounds=12)).decode()
        with self.lock, self.db:
            self.db.execute("UPDATE users SET pw_hash=?, token_version=token_version+1, fails=0, locked_until=0 WHERE user_id=?",
                            (hashed, user_id))

    def login(self, user_id: str, password: str) -> tuple[Profile, int]:
        """Retourne (profil, version de session) ou lève AccountError (même message : compte inconnu, mauvais mot de passe)."""
        bad = AccountError("Identifiant ou mot de passe incorrect.")
        raw = password.encode()[:MAX_PASSWORD_BYTES]
        row = self.db.execute("SELECT * FROM users WHERE user_id=?", (user_id,)).fetchone()
        now = self.clock()
        if row and row["locked_until"] > now:
            raise AccountError("Trop d'échecs : compte verrouillé quelques minutes.")
        ok = bcrypt.checkpw(raw, (row["pw_hash"] if row and row["pw_hash"] else _DUMMY.decode()).encode())
        if not (row and row["active"] and row["pw_hash"] and ok):
            if row:
                with self.lock, self.db:
                    fails = row["fails"] + 1
                    self.db.execute("UPDATE users SET fails=?, locked_until=? WHERE user_id=?",
                                    (0 if fails >= MAX_FAILS else fails, now + LOCK_S if fails >= MAX_FAILS else 0, user_id))
            raise bad
        with self.lock, self.db:
            self.db.execute("UPDATE users SET fails=0, locked_until=0 WHERE user_id=?", (user_id,))
        return self.profile(user_id), row["token_version"]

    def session_user(self, user_id: str, version: int) -> Profile | None:
        """Profil si la version de session est toujours celle du compte (sinon la session a été révoquée)."""
        row = self.db.execute("SELECT token_version FROM users WHERE user_id=? AND active=1", (user_id,)).fetchone()
        return self.profile(user_id) if row and row["token_version"] == version else None

    def revoke_sessions(self, user_id: str) -> None:
        with self.lock, self.db:
            self.db.execute("UPDATE users SET token_version=token_version+1 WHERE user_id=?", (user_id,))

    # ------------------------------------------------------------------ comptes de messagerie
    def resolve(self, channel: str, external_id: str) -> Profile | None:
        row = self.db.execute("SELECT user_id FROM identities WHERE channel=? AND external_id=?",
                              (channel, str(external_id))).fetchone()
        return self.profile(row["user_id"]) if row else None

    def create_link_code(self, user_id: str) -> str:
        if self.profile(user_id) is None:
            raise AccountError("Utilisateur inconnu ou désactivé.")
        code = secrets.token_urlsafe(9)
        with self.lock, self.db:
            self.db.execute("INSERT INTO link_codes VALUES (?,?,?,0)", (_h(code), user_id, self.clock() + CODE_TTL_S))
        return code

    def link(self, channel: str, external_id: str, code: str) -> str | None:
        """Consomme le code (usage unique, expiration). Retourne l'utilisateur lié, ou None."""
        if channel not in CHANNELS:
            return None
        with self.lock, self.db:
            row = self.db.execute("SELECT * FROM link_codes WHERE code_hash=?", (_h(code.strip()),)).fetchone()
            if not row or row["used"] or row["expires"] < self.clock() or not self.profile(row["user_id"]):
                return None
            self.db.execute("UPDATE link_codes SET used=1 WHERE code_hash=?", (row["code_hash"],))
            self.db.execute("INSERT OR REPLACE INTO identities VALUES (?,?,?)", (channel, str(external_id), row["user_id"]))
        return row["user_id"]

    def unlink(self, channel: str, external_id: str) -> None:
        with self.lock, self.db:
            self.db.execute("DELETE FROM identities WHERE channel=? AND external_id=?", (channel, str(external_id)))

    # ------------------------------------------------------------------ journal des actions (jamais le contenu des messages)
    def log_event(self, user_id: str, channel: str, action: str, detail: str = "") -> None:
        with self.lock, self.db:
            self.db.execute("INSERT INTO events (user_id,channel,action,detail) VALUES (?,?,?,?)",
                            (user_id, channel, action, detail[:200]))
