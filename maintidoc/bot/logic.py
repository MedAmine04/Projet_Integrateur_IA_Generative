"""Logique du bot, indépendante de Telegram : commandes → appels à l'API → messages.

Le bot ne détient AUCUN droit et aucun secret de maintenance : il transmet l'identifiant du compte de messagerie et la
clé de service à l'API, qui authentifie, autorise et décide. Les textes sont envoyés en texte brut (pas de Markdown) :
la sortie du modèle ne peut donc pas injecter de mise en forme ni de liens cachés dans la conversation.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

HELP = (
    "MaintiDoc — assistant de maintenance. Il ne pilote aucun équipement et ne remplace pas un technicien habilité.\n\n"
    "Pour commencer : /link CODE (code de liaison généré depuis votre compte web ou par un administrateur)\n\n"
    "/vehicles — véhicules accessibles\n"
    "/vehicle ID — choisir le véhicule de travail (nouvelle conversation)\n"
    "/history [ID] — dernières interventions\n"
    "/tickets [ID] — tickets ouverts\n"
    "/new — nouvelle conversation\n"
    "/whoami — votre identité et vos droits\n\n"
    "Écrivez simplement votre question, ou envoyez une photo (avec une légende). "
    "Pour un ticket : « crée un ticket pour … » ; un brouillon vous est présenté, rien n'est créé sans votre accord."
)
UNKNOWN = "Commande inconnue. Tapez /help pour la liste."
CMD = re.compile(r"^/([A-Za-z_]+)(?:@\w+)?(?:\s+(.*))?$", re.S)
ROLES = {"technician": "technicien", "admin": "chef d'atelier", "viewer": "consultation seule"}


@dataclass
class Reply:
    text: str
    buttons: list[tuple[str, str]] = field(default_factory=list)      # (libellé, commande renvoyée au bot)


class ApiClient:
    """Client HTTP de l'API. `http` : httpx.Client avec base_url (ou fastapi.testclient.TestClient)."""

    def __init__(self, http: Any, service_key: str, channel: str = "telegram"):
        self.http, self.channel = http, channel
        self.base_headers = {"X-Service-Key": service_key, "X-Channel": channel}

    def request(self, method: str, path: str, external_id: str, **kw) -> tuple[int, dict]:
        try:
            r = self.http.request(method, path, headers=self.base_headers | {"X-External-Id": str(external_id)}, **kw)
        except Exception:      # API injoignable : message générique, aucun détail technique
            return 0, {}
        try:
            body = r.json()
        except ValueError:
            body = {}
        return r.status_code, body if isinstance(body, dict) else {}


class BotLogic:
    def __init__(self, api: ApiClient):
        self.api = api

    # ------------------------------------------------------------------ entrée unique
    def handle(self, external_id: str, text: str = "", photo: bytes | None = None) -> list[Reply]:
        uid, text = str(external_id), (text or "").strip()
        m = CMD.match(text)
        if m:
            cmd, arg = m.group(1).lower(), (m.group(2) or "").strip()
            return self._command(uid, cmd, arg, photo)
        if photo is not None or text:
            return self._ask(uid, text, photo)
        return [Reply(HELP)]

    def _command(self, uid: str, cmd: str, arg: str, photo: bytes | None) -> list[Reply]:
        table = {"start": lambda: [Reply(HELP)], "help": lambda: [Reply(HELP)], "link": lambda: self._link(uid, arg),
                 "whoami": lambda: self._whoami(uid), "vehicles": lambda: self._vehicles(uid),
                 "vehicle": lambda: self._vehicle(uid, arg), "history": lambda: self._history(uid, arg),
                 "tickets": lambda: self._tickets(uid, arg), "ask": lambda: self._ask(uid, arg, photo),
                 "new": lambda: self._new(uid), "approve": lambda: self._approve(uid, arg), "cancel": lambda: self._cancel(uid)}
        return table.get(cmd, lambda: [Reply(UNKNOWN)])()

    # ------------------------------------------------------------------ erreurs
    @staticmethod
    def _error(status: int, body: dict) -> list[Reply]:
        detail = body.get("detail")
        if status in (400, 403, 409, 413, 415, 422, 429) and isinstance(detail, str):
            return [Reply(f"⛔ {detail}")]
        if status == 503 and isinstance(detail, str):
            return [Reply(f"⚠️ {detail}")]
        if status == 0:
            return [Reply("⚠️ Service MaintiDoc injoignable. Réessayez dans un instant.")]
        return [Reply("⚠️ Erreur de service. Réessayez plus tard.")]       # 401 (clé), 5xx… : aucun détail à l'utilisateur

    # ------------------------------------------------------------------ commandes
    def _link(self, uid: str, code: str) -> list[Reply]:
        if not code:
            return [Reply("Usage : /link CODE (le code est généré depuis votre compte web ou par un administrateur).")]
        st, body = self.api.request("POST", "/v1/link", uid, json={"channel": self.api.channel, "external_id": uid, "code": code})
        return [Reply(f"✅ Compte lié à l'utilisateur {body['user_id']}. Tapez /vehicles pour choisir un véhicule.")] \
            if st == 200 else self._error(st, body)

    def _me(self, uid: str) -> tuple[int, dict]:
        return self.api.request("GET", "/v1/me", uid)

    def _whoami(self, uid: str) -> list[Reply]:
        st, b = self._me(uid)
        if st != 200:
            return self._error(st, b)
        scope = "tous les véhicules" if "*" in b["equipments"] else ", ".join(b["equipments"])
        return [Reply(f"{b['display']} ({b['user_id']}) — {ROLES.get(b['role'], b['role'])}\nVéhicules : {scope}\n"
                      f"Véhicule actif : {b['vehicle'] or 'aucun'}")]

    def _vehicles(self, uid: str) -> list[Reply]:
        st, b = self.api.request("GET", "/v1/vehicles", uid)
        if st != 200:
            return self._error(st, b)
        rows = b.get("vehicles", [])
        return [Reply("Véhicules accessibles :\n" + "\n".join(f"• {v['id']} — {v['name']}" for v in rows)
                      + "\n\nChoisir : /vehicle ID", buttons=[(v["id"], f"/vehicle {v['id']}") for v in rows[:8]])] \
            if rows else [Reply("Aucun véhicule accessible avec ce compte.")]

    def _vehicle(self, uid: str, arg: str) -> list[Reply]:
        if not arg:
            return self._vehicles(uid)
        st, b = self.api.request("POST", "/v1/vehicle", uid, json={"equipment_id": arg.split()[0].upper()})
        return [Reply(f"🚗 Véhicule actif : {b['vehicle']}. Nouvelle conversation.")] if st == 200 else self._error(st, b)

    def _new(self, uid: str) -> list[Reply]:
        st, b = self.api.request("POST", "/v1/new", uid)
        return [Reply("Nouvelle conversation ouverte.")] if st == 200 else self._error(st, b)

    def _equipment(self, uid: str, arg: str) -> str | None:
        if arg.split():
            return arg.split()[0].upper()
        st, b = self._me(uid)
        return b.get("vehicle") if st == 200 else None

    def _history(self, uid: str, arg: str) -> list[Reply]:
        eq = self._equipment(uid, arg)
        if not eq:
            return [Reply("Précisez le véhicule : /history ID (ou choisissez-en un avec /vehicle ID).")]
        st, b = self.api.request("GET", f"/v1/equipment/{eq}/history", uid)
        if st != 200:
            return self._error(st, b)
        rows = b.get("interventions", [])
        return [Reply(f"Historique de {eq} :\n" + "\n".join(f"• {r['date']} ({r['technician']}) — {r['summary']}" for r in rows)
                      if rows else f"Aucune intervention enregistrée pour {eq}.")]

    def _tickets(self, uid: str, arg: str) -> list[Reply]:
        eq = self._equipment(uid, arg)
        if not eq:
            return [Reply("Précisez le véhicule : /tickets ID (ou choisissez-en un avec /vehicle ID).")]
        st, b = self.api.request("GET", f"/v1/equipment/{eq}/tickets", uid)
        if st != 200:
            return self._error(st, b)
        rows = b.get("tickets", [])
        return [Reply(f"Tickets ouverts de {eq} :\n" + "\n".join(f"• {t['id']} — {t['title']}" for t in rows)
                      if rows else f"Aucun ticket ouvert pour {eq}.")]

    # ------------------------------------------------------------------ conversation
    def _ask(self, uid: str, text: str, photo: bytes | None) -> list[Reply]:
        if not text and photo is None:
            return [Reply("Écrivez votre question ou envoyez une photo.")]
        files = {"image": ("photo.jpg", photo, "image/jpeg")} if photo is not None else None
        st, b = self.api.request("POST", "/v1/ask", uid, data={"text": text}, files=files)
        return self._render(st, b)

    def _approve(self, uid: str, digest: str) -> list[Reply]:
        digest = digest.strip().lower()
        if not re.fullmatch(r"[0-9a-f]{8,64}", digest):
            return [Reply("Usage : /approve EMPREINTE (affichée sous le brouillon) — ou utilisez le bouton ✅.")]
        return self._render(*self.api.request("POST", "/v1/tickets/approve", uid, json={"digest": digest}))

    def _cancel(self, uid: str) -> list[Reply]:
        return self._render(*self.api.request("POST", "/v1/tickets/cancel", uid))

    def _render(self, st: int, b: dict) -> list[Reply]:
        if st != 200:
            return self._error(st, b)
        text = (b.get("reply") or "").strip() or "(pas de réponse)"
        cited = [c for c in b.get("citations", []) if c.get("cited")]
        if cited:
            text += "\n\nSources :\n" + "\n".join(f"[{c['n']}] {c['document']}, p. {c['page']}" for c in cited)
        m = b.get("maintenance") or {}
        if m.get("outcome") == "done" and m.get("ticket"):
            t = m["ticket"]
            text += f"\n\n✅ Ticket {t.get('ticket_id')} {'déjà existant (doublon évité)' if t.get('duplicate') else 'créé'}."
        elif m.get("outcome") == "cancelled":
            text += "\n\n❌ Brouillon refusé : aucun ticket créé."
        elif m.get("outcome") in ("expired", "invalid", "error"):
            text += "\n\n⚠️ Aucun ticket n'a été créé."
        replies = [Reply(text)]
        if b.get("pending"):
            p, d = b["pending"], b["pending"]["draft"]
            warn = "".join(f"\n⚠️ {w}" for w in d.get("warnings", []))
            replies.append(Reply(
                f"📝 Brouillon de ticket — {d['equipment_id']}\nTitre : {d['title']}\n\n{d['description']}{warn}\n\n"
                f"Empreinte : {p['digest']} (valable {p['expires_in_s'] // 60} min)\nRien n'est créé tant que vous n'approuvez pas ce contenu exact.",
                buttons=[("✅ Approuver", f"/approve {p['digest']}"), ("❌ Refuser", "/cancel")]))
        return replies


def split_message(text: str, limit: int = 4000) -> list[str]:
    """Telegram refuse les messages > 4096 caractères : coupe sur les sauts de ligne."""
    out, cur = [], ""
    for line in text.split("\n"):
        while len(line) > limit:
            if cur:
                out.append(cur)
                cur = ""
            out.append(line[:limit])
            line = line[limit:]
        if len(cur) + len(line) + 1 > limit:
            out.append(cur)
            cur = line
        else:
            cur = f"{cur}\n{line}" if cur else line
    if cur:
        out.append(cur)
    return out or [""]
