"""Assemblage des services de l'application (clients du serveur de calcul, base vectorielle, assistant)."""
from __future__ import annotations

from dataclasses import dataclass

from .agent import Assistant
from .colab_client import ComputeClient, VisionClient
from .config import Settings
from .retrieval import Retriever
from .store import VectorStore


@dataclass
class Services:
    settings: Settings
    compute: ComputeClient
    vision: VisionClient
    store: VectorStore

    def status(self) -> dict:
        """État du serveur de calcul, sans exposer de noms de modèles à l'interface."""
        return {"calcul": self.compute.is_up(), "generation": self.vision.is_up()}

    def new_assistant(self, scope, thread_id: str) -> Assistant:
        from langchain_ollama import ChatOllama
        llm = ChatOllama(model=self.settings.llm_model, base_url=self.settings.ollama_url, temperature=0, num_ctx=8192,
                         client_kwargs={"timeout": 240})      # le premier appel peut attendre le chargement du modèle
        return Assistant(llm, Retriever(self.compute, self.store, self.vision, scope), thread_id,
                         context=lambda: self.store.outline(scope()))


def build_services() -> Services:
    s = Settings.load()
    return Services(s, ComputeClient(s), VisionClient(s), VectorStore())