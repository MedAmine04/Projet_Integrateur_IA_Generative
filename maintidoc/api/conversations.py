"""Conversations actives côté serveur : une par utilisateur, liée à un véhicule, avec expiration."""
from __future__ import annotations

import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Callable

from ..profiles import Profile

MAX_AGE_S = 7 * 3600          # inférieur à la validité (8 h) du jeton d'accès donné au serveur MCP
MAX_IDLE_S = 2 * 3600
MAX_CONVERSATIONS = 200


@dataclass
class Conversation:
    assistant: object
    equipment_id: str | None
    profile: Profile
    created: float
    last: float
    lock: threading.Lock = field(default_factory=threading.Lock)     # une demande à la fois par utilisateur


class Conversations:
    """`factory(profile, equipment_id, thread_id)` construit l'assistant ; les droits sont ceux du profil relu en base."""

    def __init__(self, factory: Callable[[Profile, str | None, str], object], clock=time.time):
        self.factory, self.clock = factory, clock
        self.items: dict[str, Conversation] = {}
        self.guard = threading.Lock()

    def peek(self, user_id: str) -> Conversation | None:
        return self.items.get(user_id)

    def get(self, profile: Profile, equipment_id: str | None) -> Conversation:
        now = self.clock()
        with self.guard:
            conv = self.items.get(profile.user_id)
            stale = conv is None or conv.equipment_id != equipment_id or conv.profile != profile \
                or now - conv.created > MAX_AGE_S or now - conv.last > MAX_IDLE_S
            if stale:     # véhicule, rôle ou périmètre modifiés (ou conversation trop ancienne) : on repart de zéro
                self._evict(now)
                conv = Conversation(self.factory(profile, equipment_id, uuid.uuid4().hex), equipment_id, profile, now, now)
                self.items[profile.user_id] = conv
            conv.last = now
            return conv

    def reset(self, user_id: str) -> None:
        with self.guard:
            self.items.pop(user_id, None)

    def _evict(self, now: float) -> None:
        for uid in [u for u, c in self.items.items() if now - c.last > MAX_IDLE_S and not c.lock.locked()]:
            del self.items[uid]
        while len(self.items) >= MAX_CONVERSATIONS:
            oldest = min(self.items, key=lambda u: self.items[u].last)
            del self.items[oldest]
