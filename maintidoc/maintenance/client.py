"""Client MCP synchrone du backend (Étape 3, L3.3).
Deux modes : serveur en processus (tests, démo) ou sous-processus stdio avec jeton d'accès (déploiement)."""
from __future__ import annotations

import asyncio
import concurrent.futures
import json
import os
import sys
from typing import Any

from mcp.client import Client
from mcp.client.stdio import StdioServerParameters

from ..config import MAINTENANCE_DB, ROOT


class MCPCallError(Exception):
    """Le serveur MCP a refusé ou échoué (message déjà sans détail interne)."""


def _run(coro):
    """Exécute une coroutine depuis du code synchrone, même si une boucle asyncio tourne déjà (FastAPI, Streamlit)."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    with concurrent.futures.ThreadPoolExecutor(1) as pool:
        return pool.submit(asyncio.run, coro).result()


class MaintenanceClient:
    def __init__(self, server=None, *, secret: str = "", access_token: str = "", db_path: str = str(MAINTENANCE_DB)):
        """server : instance MCPServer (en processus). Sinon un serveur stdio est lancé avec secret + access_token."""
        self._server, self._secret, self._token, self._db = server, secret, access_token, db_path

    def _target(self):
        if self._server is not None:
            return self._server
        return StdioServerParameters(command=sys.executable, args=["-m", "maintidoc.maintenance.server"],
                                     env={"MAINTIDOC_SECRET": self._secret, "MAINTIDOC_ACCESS_TOKEN": self._token,
                                          "MAINTIDOC_DB": self._db, "PATH": os.environ.get("PATH", ""),
                                          "SYSTEMROOT": os.environ.get("SYSTEMROOT", "")},      # SYSTEMROOT : requis par Python sous Windows
                                     cwd=str(ROOT))

    async def _call(self, name: str, args: dict) -> dict[str, Any]:
        async with Client(self._target()) as client:
            res = await client.call_tool(name, args)
        if res.is_error:
            text = " ".join(getattr(c, "text", "") for c in res.content).strip()
            raise MCPCallError(text.split(": ", 1)[-1] if text.startswith("Error executing tool") else (text or "Appel refusé."))
        if res.structured_content:
            return res.structured_content
        return json.loads(res.content[0].text)

    def call(self, name: str, **args) -> dict[str, Any]:
        return _run(self._call(name, args))

    def get_equipment_history(self, equipment_id: str) -> dict:
        return self.call("get_equipment_history", equipment_id=equipment_id)

    def get_open_tickets(self, equipment_id: str) -> dict:
        return self.call("get_open_tickets", equipment_id=equipment_id)

    def create_ticket(self, equipment_id: str, title: str, description: str, approval_token: str) -> dict:
        return self.call("create_ticket", equipment_id=equipment_id, title=title, description=description,
                         approval_token=approval_token)
