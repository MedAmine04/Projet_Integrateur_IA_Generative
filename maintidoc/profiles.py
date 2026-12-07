"""Profils utilisateurs SIMULÉS (rôle et périmètre de véhicules). Un vrai annuaire / SSO relève de l'Étape 4.

Ce qui compte ici : l'identité et les droits sont portés par un jeton signé fourni au serveur MCP, jamais par un
argument d'outil que le modèle pourrait inventer.
"""
from __future__ import annotations

from dataclasses import dataclass

from .maintenance.security import Principal

ROLE_LABELS = {"technician": "Technicien", "admin": "Chef d'atelier", "viewer": "Consultation seule"}


@dataclass(frozen=True)
class Profile:
    user_id: str
    display: str
    role: str
    equipments: tuple[str, ...]

    @property
    def principal(self) -> Principal:
        return Principal(self.user_id, self.role, self.equipments)

    @property
    def label(self) -> str:
        return f"{self.display} — {ROLE_LABELS[self.role]}"


PROFILES = {p.user_id: p for p in (
    Profile("tech.amrani", "Karim Amrani", "technician", ("*",)),
    Profile("tech.benali", "Sara Benali", "technician", ("MB-AMG-C43-01", "MB-AMG-C43-03", "MB-AMG-C43-06")),
    Profile("chef.idrissi", "Youssef Idrissi", "admin", ("*",)),
    Profile("lecture.audit", "Compte de consultation", "viewer", ("*",)),
)}
DEFAULT_PROFILE = "tech.amrani"
