"""
api/incident_portal.py  (components 6 & 7 — the ITSM-style incident portal)
-------------------------------------------------------------------
A deliberately *independent* ticketing system with an exposed REST API, the
stand-in for ServiceNow / Remedy in the ITSM integration. The NOC Copilot's
TicketingAgent POSTs to /api/tickets and gets back a ticket number (component 7);
a human can also raise a ticket from the bundled HTML portal (component 6).

Run:  uvicorn api.incident_portal:app --port 8003
"""
from __future__ import annotations
import os
import sqlite3
import sys
import uuid
from datetime import datetime, timezone

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
DB_PATH = os.path.join(ROOT, "db", "noc.db")
UI = os.path.join(ROOT, "ui", "incident_portal.html")

app = FastAPI(title="Incident Portal (ITSM)", version="1.0")


def _conn() -> sqlite3.Connection:
    c = sqlite3.connect(DB_PATH)
    c.row_factory = sqlite3.Row
    return c


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _new_number() -> str:
    return "INC" + datetime.now().strftime("%Y%m%d") + uuid.uuid4().hex[:6].upper()


class TicketIn(BaseModel):
    title: str
    priority: str = "P3"
    site: str = "UNKNOWN"
    description: str = ""
    incident_id: str | None = None
    source: str = "manual"


@app.get("/", response_class=HTMLResponse)
def home() -> str:
    if os.path.exists(UI):
        return open(UI, encoding="utf-8").read()
    return "<h1>Incident Portal</h1><p>UI file missing.</p>"


@app.post("/api/tickets")
def create_ticket(t: TicketIn) -> dict:
    """Create a ticket and return its number. Called by the NOC Copilot
    (component 7) and by the human portal form (component 6)."""
    num = _new_number()
    conn = _conn()
    conn.execute(
        """INSERT INTO tickets (ticket_number, created_ts, title, priority,
           site, description, source, status, incident_id)
           VALUES (?,?,?,?,?,?,?, 'Open', ?)""",
        (num, _now(), t.title, t.priority, t.site, t.description,
         t.source, t.incident_id))
    conn.commit()
    conn.close()
    return {"ticket_number": num, "status": "Open", "created_ts": _now()}


@app.get("/api/tickets")
def list_tickets(limit: int = 100) -> list[dict]:
    conn = _conn()
    rows = conn.execute("SELECT * FROM tickets ORDER BY created_ts DESC "
                        "LIMIT ?", (limit,)).fetchall()
    conn.close()
    return [dict(r) for r in rows]


@app.get("/api/tickets/{number}")
def get_ticket(number: str) -> dict:
    conn = _conn()
    row = conn.execute("SELECT * FROM tickets WHERE ticket_number=?",
                       (number,)).fetchone()
    conn.close()
    if not row:
        raise HTTPException(404, f"ticket {number} not found")
    return dict(row)


class StatusIn(BaseModel):
    status: str


@app.patch("/api/tickets/{number}")
def update_status(number: str, s: StatusIn) -> dict:
    conn = _conn()
    cur = conn.execute("UPDATE tickets SET status=? WHERE ticket_number=?",
                       (s.status, number))
    conn.commit()
    conn.close()
    if cur.rowcount == 0:
        raise HTTPException(404, f"ticket {number} not found")
    return {"ticket_number": number, "status": s.status}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8003)
