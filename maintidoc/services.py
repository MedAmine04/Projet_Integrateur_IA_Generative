"""Assemblage des services de l'application (clients du serveur de calcul, base vectorielle, assistant)."""
from __future__ import annotations

from dataclasses import dataclass

from .agent import Assistant
from .colab_client import ComputeClient, VisionClient
from .config import MAINTENANCE_DB, Settings, load_secret
from .maintenance.client import MaintenanceClient
from .maintenance.security import issue_access_token
from .maintenance.store import Store
from .profiles import Profile
from .retrieval import Retriever
from .store import VectorStore
from .ticketing import Maintenance


@dataclass
class Services:
    settings: Settings
    compute: ComputeClient
    vision: VisionClient
    store: VectorStore
    maintenance_store: Store
    secret: str

    def status(self) -> dict:
        """État du serveur de calcul, sans exposer de noms de modèles à l'interface."""
        return {"calcul": self.compute.is_up(), "generation": self.vision.is_up()}

    def new_assistant(self, scope, thread_id: str, profile: Profile | None = None, equipment_id: str | None = None) -> Assistant:
        """Assistant d'une conversation. Avec un profil ET un véhicule, les outils de maintenance (MCP) sont activés."""
        from langchain_ollama import ChatOllama
        llm = ChatOllama(model=self.settings.llm_model, base_url=self.settings.ollama_url, temperature=0, num_ctx=8192,
                         client_kwargs={"timeout": 240})      # le premier appel peut attendre le chargement du modèle
        maintenance = None
        if profile and equipment_id:
            # l'identité et les droits voyagent dans un jeton signé donné au serveur MCP, pas dans les arguments d'outils
            token = issue_access_token(self.secret, profile.principal, ttl_s=8 * 3600)
            client = MaintenanceClient(secret=self.secret, access_token=token, db_path=str(MAINTENANCE_DB))
            name = next((e["name"] for e in self.maintenance_store.equipments() if e["id"] == equipment_id), "")
            maintenance = Maintenance(client, self.secret, profile.user_id, equipment_id,
                                      can_create=profile.principal.can_create_ticket(equipment_id),
                                      equipment_label=f"{equipment_id} ({name})" if name else equipment_id)
        return Assistant(llm, Retriever(self.compute, self.store, self.vision, scope), thread_id,
                         context=lambda: self.store.outline(scope()), maintenance=maintenance)


def build_services() -> Services:
    s = Settings.load()
    return Services(s, ComputeClient(s), VisionClient(s), VectorStore(), Store(MAINTENANCE_DB), load_secret())
