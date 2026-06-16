"""
api/noc_api.py  (components 2 & 8 — the NOC Copilot backend + dashboard API)
-------------------------------------------------------------------
Exposes the copilot to the outside world:

  * POST /ingest            - log-generation engine pushes raw events here (comp 2)
  * POST /process           - run the agent pipeline over all new events (comp 1)
  * GET  /incidents         - worked incidents with RCA / next steps / fix (comp 8)
  * GET  /incidents/{id}    - one incident + full agent audit trail + actions
  * POST /actions/{id}/approve - approve & execute a gated state-changing action
  * GET  /stats             - KPI tiles (noise reduction, auto vs manual, counts)
  * GET  /catalog           - the 25-row incident knowledge base
  * GET  /                  - the single-file NOC dashboard (comp 8)

Run:  uvicorn api.noc_api:app --port 8002
"""
from __future__ import annotations
import json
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
from agents.pipeline import Orchestrator           # noqa: E402
from agents import tools                            # noqa: E402
from llm import client as llm                       # noqa: E402

DB_PATH = os.path.join(ROOT, "db", "noc.db")
UI = os.path.join(ROOT, "ui", "noc_dashboard.html")

app = FastAPI(title="NOC Agentic Copilot", version="1.0")
ORCH = Orchestrator()


def _conn() -> sqlite3.Connection:
    c = sqlite3.connect(DB_PATH)
    c.row_factory = sqlite3.Row
    return c


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


# --------------------------------------------------------------------------- #
# Component 2 — ingest endpoint the log engine feeds
# --------------------------------------------------------------------------- #
class RawEvent(BaseModel):
    ts: str | None = None
    device: str = ""
    site: str = ""
    severity: str = "info"
    source: str = "syslog"
    signal: str = ""
    message: str = ""
    metrics: dict = {}
    catalog_hint: int = 0


@app.post("/ingest")
def ingest(ev: RawEvent) -> dict:
    eid = uuid.uuid4().hex
    conn = _conn()
    conn.execute(
        """INSERT INTO raw_events (event_id, ts, device, site, severity, source,
           signal, message, metrics_json, catalog_hint, processed)
           VALUES (?,?,?,?,?,?,?,?,?,?,0)""",
        (eid, ev.ts or _now(), ev.device, ev.site, ev.severity, ev.source,
         ev.signal, ev.message, json.dumps(ev.metrics), ev.catalog_hint))
    conn.commit()
    conn.close()
    return {"event_id": eid, "accepted": True}


@app.post("/ingest/batch")
def ingest_batch(events: list[RawEvent]) -> dict:
    conn = _conn()
    n = 0
    for ev in events:
        conn.execute(
            """INSERT INTO raw_events (event_id, ts, device, site, severity,
               source, signal, message, metrics_json, catalog_hint, processed)
               VALUES (?,?,?,?,?,?,?,?,?,?,0)""",
            (uuid.uuid4().hex, ev.ts or _now(), ev.device, ev.site, ev.severity,
             ev.source, ev.signal, ev.message, json.dumps(ev.metrics),
             ev.catalog_hint))
        n += 1
    conn.commit()
    conn.close()
    return {"accepted": n}


# --------------------------------------------------------------------------- #
# Component 2 — convenience: inject a synthetic alarm burst (demo button)
# --------------------------------------------------------------------------- #
@app.post("/simulate")
def simulate(catalog: int | None = None, site: str | None = None,
             noise: int = 4) -> dict:
    """Inject one correlated alarm burst (+ noise) for a catalog id. If no id is
    given, a random incident type is chosen. Mirrors what the standalone log
    engine does, so the dashboard is demoable without a separate process."""
    import random
    from log_engine import generator as gen
    matrix = gen.load_matrix()
    row = next((r for r in matrix if r["id"] == catalog), None) if catalog \
        else random.choice(matrix)
    if row is None:
        raise HTTPException(400, f"catalog id {catalog} not in 1..25")
    events = gen.generate_burst(row, site=site, noise=noise)
    gen.write_batch(events, DB_PATH)
    return {"injected_events": len(events), "catalog_id": row["id"],
            "issue": row["issue"], "site": events[0]["site"]}


# --------------------------------------------------------------------------- #
# Component 1 — trigger the agent pipeline
# --------------------------------------------------------------------------- #
@app.post("/process")
def process() -> dict:
    results = ORCH.run_once()
    return {"processed": len(results), "incidents": results}


# --------------------------------------------------------------------------- #
# Component 8 — incidents with RCA, next steps, permanent fix
# --------------------------------------------------------------------------- #
@app.get("/incidents")
def incidents(limit: int = 100) -> list[dict]:
    conn = _conn()
    rows = conn.execute("SELECT * FROM incidents ORDER BY created_ts DESC "
                        "LIMIT ?", (limit,)).fetchall()
    out = []
    for r in rows:
        d = dict(r)
        d["rag_citations"] = json.loads(d.get("rag_citations") or "[]")
        out.append(d)
    conn.close()
    return out


@app.get("/incidents/{incident_id}")
def incident_detail(incident_id: str) -> dict:
    conn = _conn()
    row = conn.execute("SELECT * FROM incidents WHERE incident_id=?",
                       (incident_id,)).fetchone()
    if not row:
        conn.close()
        raise HTTPException(404, f"incident {incident_id} not found")
    d = dict(row)
    d["rag_citations"] = json.loads(d.get("rag_citations") or "[]")
    d["agent_runs"] = [dict(x) for x in conn.execute(
        "SELECT agent, ts, input_json, output_json, duration_ms FROM agent_runs "
        "WHERE incident_id=? ORDER BY ts", (incident_id,)).fetchall()]
    d["actions"] = [dict(x) for x in conn.execute(
        "SELECT action_id, action_type, target, requires_approval, approved, "
        "status, result_json FROM action_log WHERE incident_id=? ORDER BY ts",
        (incident_id,)).fetchall()]
    conn.close()
    return d


# --------------------------------------------------------------------------- #
# Human-in-the-loop — approve & execute a gated action
# --------------------------------------------------------------------------- #
@app.post("/actions/{action_id}/approve")
def approve_action(action_id: str) -> dict:
    conn = _conn()
    row = conn.execute("SELECT * FROM action_log WHERE action_id=?",
                       (action_id,)).fetchone()
    if not row:
        conn.close()
        raise HTTPException(404, f"action {action_id} not found")
    if row["approved"]:
        conn.close()
        return {"action_id": action_id, "status": row["status"],
                "note": "already approved"}
    res = tools.DEVICE.call(row["action_type"], row["target"])
    conn.execute("UPDATE action_log SET approved=1, status='executed', "
                 "result_json=? WHERE action_id=?",
                 (json.dumps(res["result"]), action_id))
    # if no more gated actions remain, flip the incident to auto-remediating
    remaining = conn.execute(
        "SELECT COUNT(*) FROM action_log WHERE incident_id=? AND "
        "requires_approval=1 AND approved=0", (row["incident_id"],)).fetchone()[0]
    if remaining == 0:
        conn.execute("UPDATE incidents SET status='auto-remediating' "
                     "WHERE incident_id=?", (row["incident_id"],))
    conn.commit()
    conn.close()
    return {"action_id": action_id, "status": "executed",
            "result": res["result"]}


# --------------------------------------------------------------------------- #
# Component 8 — KPI tiles
# --------------------------------------------------------------------------- #
@app.get("/stats")
def stats() -> dict:
    conn = _conn()
    total = conn.execute("SELECT COUNT(*) FROM incidents").fetchone()[0]
    by_prio = {r[0]: r[1] for r in conn.execute(
        "SELECT predicted_priority, COUNT(*) FROM incidents "
        "GROUP BY predicted_priority").fetchall()}
    avg_dedup = conn.execute(
        "SELECT AVG(dedup_ratio) FROM correlated_alerts "
        "WHERE status='materialized'").fetchone()[0] or 0.0
    executed = conn.execute(
        "SELECT COUNT(*) FROM action_log WHERE status='executed'").fetchone()[0]
    awaiting = conn.execute(
        "SELECT COUNT(*) FROM action_log WHERE status='awaiting-approval'"
        ).fetchone()[0]
    tickets = conn.execute("SELECT COUNT(*) FROM tickets").fetchone()[0]
    raw = conn.execute("SELECT COUNT(*) FROM raw_events").fetchone()[0]
    conn.close()
    return {
        "incidents": total,
        "by_priority": by_prio,
        "avg_noise_reduction_pct": round(avg_dedup * 100, 1),
        "actions_executed": executed,
        "actions_awaiting_approval": awaiting,
        "tickets": tickets,
        "raw_events_ingested": raw,
        "llm_online": llm.available(),
    }


@app.get("/catalog")
def catalog() -> list[dict]:
    conn = _conn()
    rows = conn.execute("SELECT * FROM incident_catalog ORDER BY id").fetchall()
    conn.close()
    return [dict(r) for r in rows]


@app.get("/", response_class=HTMLResponse)
def home() -> str:
    if os.path.exists(UI):
        return open(UI, encoding="utf-8").read()
    return "<h1>NOC Copilot</h1><p>UI file missing.</p>"


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8002)
