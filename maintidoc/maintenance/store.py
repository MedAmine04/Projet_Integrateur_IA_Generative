"""Stockage SQLite du service de maintenance simulé : équipements, interventions, tickets, approbations utilisées."""
from __future__ import annotations

import json
import sqlite3
import threading
from pathlib import Path

SEED = Path(__file__).resolve().parents[2] / "data" / "maintenance" / "seed.json"

SCHEMA = """
CREATE TABLE IF NOT EXISTS equipments (id TEXT PRIMARY KEY, name TEXT, family TEXT);
CREATE TABLE IF NOT EXISTS interventions (id INTEGER PRIMARY KEY AUTOINCREMENT, equipment_id TEXT, date TEXT,
    technician TEXT, summary TEXT);
CREATE TABLE IF NOT EXISTS tickets (id TEXT PRIMARY KEY, equipment_id TEXT, title TEXT, description TEXT,
    status TEXT, created_by TEXT, created_at TEXT, content_hash TEXT);
CREATE TABLE IF NOT EXISTS approvals (jti TEXT PRIMARY KEY, ticket_id TEXT, user_id TEXT);
CREATE TABLE IF NOT EXISTS audit (id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT DEFAULT CURRENT_TIMESTAMP,
    user_id TEXT, tool TEXT, equipment_id TEXT, outcome TEXT);
"""


class Store:
    def __init__(self, path: str | Path = ":memory:", seed: bool = True):
        if str(path) != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(path), check_same_thread=False, timeout=10)
        self.db.row_factory = sqlite3.Row
        if str(path) != ":memory:":
            self.db.execute("PRAGMA journal_mode=WAL")      # l'application et le serveur MCP (autre processus) y accèdent
        self.lock = threading.Lock()
        self.db.executescript(SCHEMA)
        if seed and not self.db.execute("SELECT 1 FROM equipments LIMIT 1").fetchone():
            self.load_seed()

    def load_seed(self, path: Path = SEED) -> None:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        with self.lock, self.db:
            for e in data["equipments"]:
                self.db.execute("INSERT OR IGNORE INTO equipments VALUES (?,?,?)", (e["id"], e["name"], e["family"]))
            for i in data["interventions"]:
                self.db.execute("INSERT INTO interventions (equipment_id,date,technician,summary) VALUES (?,?,?,?)",
                                (i["equipment_id"], i["date"], i["technician"], i["summary"]))
            for t in data["tickets"]:
                self.db.execute("INSERT OR IGNORE INTO tickets VALUES (?,?,?,?,?,?,?,?)",
                                (t["id"], t["equipment_id"], t["title"], t["description"], t["status"],
                                 t["created_by"], t["created_at"], ""))

    def equipments(self, allowed: tuple[str, ...] | list[str] | None = None) -> list[dict]:
        """Liste des équipements (restreinte au périmètre de l'utilisateur ; ("*",) ou None = tous)."""
        rows = [dict(r) for r in self.db.execute("SELECT id,name,family FROM equipments ORDER BY id")]
        return rows if not allowed or "*" in allowed else [r for r in rows if r["id"] in allowed]

    def recent_calls(self, user_id: str, seconds: float) -> int:
        """Nombre d'appels d'outils de cet utilisateur sur la dernière fenêtre (limite de débit commune à tous les processus)."""
        return self.db.execute("SELECT COUNT(*) FROM audit WHERE user_id=? AND ts >= datetime('now', ?)",
                               (user_id, f"-{int(seconds)} seconds")).fetchone()[0]

    def equipment_exists(self, equipment_id: str) -> bool:
        return self.db.execute("SELECT 1 FROM equipments WHERE id=?", (equipment_id,)).fetchone() is not None

    def history(self, equipment_id: str, limit: int = 10) -> list[dict]:
        rows = self.db.execute("SELECT date,technician,summary FROM interventions WHERE equipment_id=? "
                               "ORDER BY date DESC, id DESC LIMIT ?", (equipment_id, limit)).fetchall()
        return [dict(r) for r in rows]

    def open_tickets(self, equipment_id: str) -> list[dict]:
        rows = self.db.execute("SELECT id,title,description,status,created_by,created_at FROM tickets "
                               "WHERE equipment_id=? AND status='open' ORDER BY created_at DESC", (equipment_id,)).fetchall()
        return [dict(r) for r in rows]

    def ticket_by_hash(self, chash: str) -> dict | None:
        row = self.db.execute("SELECT * FROM tickets WHERE content_hash=?", (chash,)).fetchone()
        return dict(row) if row else None

    def approval_ticket(self, jti: str) -> str | None:
        row = self.db.execute("SELECT ticket_id FROM approvals WHERE jti=?", (jti,)).fetchone()
        return row["ticket_id"] if row else None

    def create_ticket(self, *, jti: str, equipment_id: str, title: str, description: str, user_id: str,
                      chash: str) -> tuple[dict, bool]:
        """Crée le ticket une seule fois. Retourne (ticket, doublon). Atomique."""
        with self.lock, self.db:
            known = self.approval_ticket(jti)      # même approbation rejouée (ex. nouvelle tentative réseau)
            if known:
                return dict(self.db.execute("SELECT * FROM tickets WHERE id=?", (known,)).fetchone()), True
            same = self.ticket_by_hash(chash)      # même contenu déjà créé (approbation différente)
            if same and same["status"] == "open":
                self.db.execute("INSERT INTO approvals VALUES (?,?,?)", (jti, same["id"], user_id))
                return same, True
            n = self.db.execute("SELECT COUNT(*) FROM tickets").fetchone()[0] + 1
            tid = f"TKT-{n:04d}"
            self.db.execute("INSERT INTO tickets VALUES (?,?,?,?,?,?,datetime('now'),?)",
                            (tid, equipment_id, title, description, "open", user_id, chash))
            self.db.execute("INSERT INTO approvals VALUES (?,?,?)", (jti, tid, user_id))
            return dict(self.db.execute("SELECT * FROM tickets WHERE id=?", (tid,)).fetchone()), False

    def log(self, user_id: str, tool: str, equipment_id: str, outcome: str) -> None:
        with self.lock, self.db:
            self.db.execute("INSERT INTO audit (user_id,tool,equipment_id,outcome) VALUES (?,?,?,?)",
                            (user_id, tool, equipment_id, outcome))

    def audit(self, limit: int = 50) -> list[dict]:
        return [dict(r) for r in self.db.execute("SELECT * FROM audit ORDER BY id DESC LIMIT ?", (limit,))]
