"""Point d'entrée :  uvicorn maintidoc.api.main:app --host 0.0.0.0 --port 8000

Variables : MAINTIDOC_SECRET (signature des jetons), MAINTIDOC_SERVICE_KEY (clé du bot, 16 caractères minimum),
OLLAMA_BASE_URL / EMBED_BASE_URL / EMBED_API_KEY (serveur de calcul), voir .env.example.
"""
from __future__ import annotations

import logging
import os

from ..accounts import Accounts
from ..config import load_env, load_secret
from ..services import build_services
from .app import create_app
from .conversations import Conversations

load_env()
logging.basicConfig(level=os.environ.get("LOG_LEVEL", "INFO"), format="%(asctime)s %(levelname)s %(name)s %(message)s")

services = build_services()
accounts = Accounts(services.maintenance_store)
service_key = os.environ.get("MAINTIDOC_SERVICE_KEY", "").strip()
if service_key and len(service_key) < 16:
    raise SystemExit("MAINTIDOC_SERVICE_KEY doit contenir au moins 16 caractères.")


def _factory(profile, equipment_id, thread_id):
    return services.new_assistant(lambda: None, thread_id, profile, equipment_id)


app = create_app(accounts=accounts, maintenance_store=services.maintenance_store, conversations=Conversations(_factory),
                 secret=load_secret(), service_key=service_key)
