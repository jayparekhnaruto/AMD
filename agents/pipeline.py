"""
agents/pipeline.py  (component 1 — agents at each step)
-------------------------------------------------------------------
Eight cooperating agents take an incident from raw alarms to a ticketed,
explained, partially auto-remediated incident. Each agent writes an audit row to
agent_runs. The pipeline is deterministic (ML+RAG+matrix) and *upgrades* to the
local LLM for narrative RCA when the MI300X endpoint is up. The same agents are
wrapped as a CrewAI crew in agents/crew.py.

Flow:
  TriageAgent -> ClassifierAgent -> RCAAgent -> PriorityAgent
             -> RemediationPlannerAgent -> KnowledgeFixAgent
             -> TicketingAgent -> AutoExecutorAgent
"""
from __future__ import annotations
import json
import os
import sqlite3
import sys
import time
import uuid
from collections import defaultdict
from datetime import datetime, timezone

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from agents import tools                              # noqa: E402
from llm import client as llm                         # noqa: E402

DB_PATH = os.path.join(ROOT, "db", "noc.db")
MATRIX = {r["id"]: r for r in json.load(
    open(os.path.join(ROOT, "data", "incident_matrix.json")))}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _conn() -> sqlite3.Connection:
    c = sqlite3.connect(DB_PATH)
    c.row_factory = sqlite3.Row
    return c


def _triage_rank(triage: str) -> int:
    t = (triage or "").lower()
    return 3 if "critical" in t else 2 if "high" in t else 1


def _audit(conn, incident_id, agent, inp, out, ms):
    conn.execute("INSERT INTO agent_runs (run_id, incident_id, ts, agent, "
                 "input_json, output_json, duration_ms) VALUES (?,?,?,?,?,?,?)",
                 (uuid.uuid4().hex, incident_id, _now(), agent,
                  json.dumps(inp)[:4000], json.dumps(out)[:4000], ms))


# --------------------------------------------------------------------------- #
class TriageAgent:
    """Correlate raw events into site clusters and apply noise reduction."""
    name = "TriageAgent"

    def run(self, conn) -> list[dict]:
        rows = conn.execute("SELECT * FROM raw_events WHERE processed=0 "
                            "ORDER BY ts").fetchall()
        by_site = defaultdict(list)
        for r in rows:
            by_site[r["site"]].append(dict(r))

        clusters = []
        for site, events in by_site.items():
            real = [e for e in events if e["catalog_hint"] != 0]
            if not real:
                for e in events:
                    conn.execute("UPDATE raw_events SET processed=1 WHERE event_id=?",
                                 (e["event_id"],))
                continue
            seen, deduped = set(), []
            for e in real:
                key = (e["device"], e["signal"])
                if key not in seen:
                    seen.add(key)
                    deduped.append(e)
            dedup_ratio = 1 - (len(deduped) / max(len(events), 1))
            alert_id = uuid.uuid4().hex
            top_signal = max(((e["signal"], sum(1 for x in real if x["signal"] == e["signal"]))
                              for e in real), key=lambda t: t[1])[0]
            conn.execute("""INSERT INTO correlated_alerts (alert_id, created_ts, site,
                            window_start, window_end, event_count, raw_event_ids,
                            top_signal, dedup_ratio, status) VALUES (?,?,?,?,?,?,?,?,?, 'new')""",
                         (alert_id, _now(), site, events[0]["ts"], events[-1]["ts"],
                          len(events), json.dumps([e["event_id"] for e in events]),
                          top_signal, round(dedup_ratio, 3)))
            for e in events:
                conn.execute("UPDATE raw_events SET processed=1 WHERE event_id=?",
                             (e["event_id"],))
            metrics = {}
            for e in deduped:
                metrics.update(json.loads(e["metrics_json"] or "{}"))
            text = " ".join(sorted({e["signal"] for e in deduped})).lower() + " " + \
                   " ".join(e["message"] for e in deduped).lower()
            clusters.append({"alert_id": alert_id, "site": site, "text": text,
                             "metrics": metrics, "events": deduped,
                             "raw_event_count": len(events),
                             "dedup_ratio": round(dedup_ratio, 3)})
        conn.commit()
        return clusters


class ClassifierAgent:
    name = "ClassifierAgent"

    def run(self, conn, cluster, incident_id) -> dict:
        t0 = time.time()
        cid, conf = tools.ml_classify_type(cluster["text"], cluster["metrics"])
        anomaly = tools.ml_anomaly_score(cluster["metrics"])
        out = {"catalog_id": cid, "confidence": round(conf, 3),
               "anomaly_score": round(anomaly, 3),
               "issue": MATRIX[cid]["issue"], "type": MATRIX[cid]["type"]}
        _audit(conn, incident_id, self.name, {"text": cluster["text"][:200]},
               out, int((time.time() - t0) * 1000))
        return out


class RCAAgent:
    name = "RCAAgent"

    def run(self, conn, cluster, cls, incident_id) -> dict:
        t0 = time.time()
        row = MATRIX[cls["catalog_id"]]
        chunks = tools.rag_lookup(cluster["text"], k=4)
        citations = [{"catalog_id": c["catalog_id"], "field": c["field"],
                      "score": round(c["score"], 3)} for c in chunks]
        grounding = "\n".join(f"- {c['text']}" for c in chunks)
        summary = None
        if llm.available():                     # MI300X local LLM path
            summary = llm.chat(
                system="You are the Telecom NOC Copilot. Give a tight 2-3 sentence "
                       "RCA grounded ONLY in the provided runbook context.",
                user=f"Site {cluster['site']} alarms: {cluster['text'][:400]}\n\n"
                     f"Runbook context:\n{grounding}\n\nWrite the RCA.")
        if not summary:                          # deterministic fallback
            summary = (f"Pattern at {cluster['site']} matches '{row['issue']}' "
                       f"({row['type']}). Most likely cause: {row['likely_rca']} "
                       f"Impact: {row['business_impact']}.")
        out = {"rca_summary": summary, "citations": citations,
               "grounded_on_llm": llm.available()}
        _audit(conn, incident_id, self.name,
               {"catalog_id": cls["catalog_id"]}, out, int((time.time() - t0) * 1000))
        return out


class PriorityAgent:
    name = "PriorityAgent"

    def run(self, conn, cluster, cls, incident_id) -> dict:
        t0 = time.time()
        row = MATRIX[cls["catalog_id"]]
        affected_sites = 1
        affected_users = max(20, int(cluster["raw_event_count"] * 35))
        prio = tools.ml_predict_priority(cluster["metrics"], affected_sites,
                                         affected_users, _triage_rank(row["triage"]))
        out = {"predicted_priority": prio, "triage_label": row["triage"],
               "ticket_rule": row["ticket_priority"]}
        _audit(conn, incident_id, self.name, {"users": affected_users}, out,
               int((time.time() - t0) * 1000))
        return out


class RemediationPlannerAgent:
    name = "RemediationPlannerAgent"

    def run(self, conn, cls, incident_id) -> dict:
        t0 = time.time()
        row = MATRIX[cls["catalog_id"]]
        plan = tools.plan_actions(row)
        out = {"next_automated_action": row["next_automated_action"],
               "next_human_action": row["next_human_action"],
               "action_plan": plan}
        _audit(conn, incident_id, self.name, {"catalog_id": cls["catalog_id"]},
               out, int((time.time() - t0) * 1000))
        return out


class KnowledgeFixAgent:
    name = "KnowledgeFixAgent"

    def run(self, conn, cls, incident_id) -> dict:
        t0 = time.time()
        row = MATRIX[cls["catalog_id"]]
        out = {"permanent_fix": row["permanent_fix"], "algorithm": row["algorithm"]}
        _audit(conn, incident_id, self.name, {"catalog_id": cls["catalog_id"]},
               out, int((time.time() - t0) * 1000))
        return out


class TicketingAgent:
    name = "TicketingAgent"

    def run(self, conn, cluster, cls, prio, rca, incident_id) -> dict:
        t0 = time.time()
        row = MATRIX[cls["catalog_id"]]
        # commit first so the portal/DB sees a consistent incident row if needed
        conn.commit()
        ticket = tools.create_ticket(
            title=f"{row['issue']} @ {cluster['site']}",
            priority=prio["predicted_priority"], site=cluster["site"],
            description=rca["rca_summary"], incident_id=incident_id)
        out = {"ticket_number": ticket}
        _audit(conn, incident_id, self.name, {"site": cluster["site"]}, out,
               int((time.time() - t0) * 1000))
        return out


class AutoExecutorAgent:
    name = "AutoExecutorAgent"

    def run(self, conn, plan, incident_id) -> dict:
        t0 = time.time()
        executed, queued = [], []
        for step in plan["action_plan"]:
            aid = uuid.uuid4().hex
            if step["requires_approval"]:
                conn.execute("""INSERT INTO action_log (action_id, incident_id, ts,
                    action_type, target, requires_approval, approved, status, result_json)
                    VALUES (?,?,?,?,?,1,0,'awaiting-approval','{}')""",
                             (aid, incident_id, _now(), step["action_type"], step["target"]))
                queued.append(step["action_type"])
            else:
                res = tools.DEVICE.call(step["action_type"], step["target"])
                conn.execute("""INSERT INTO action_log (action_id, incident_id, ts,
                    action_type, target, requires_approval, approved, status, result_json)
                    VALUES (?,?,?,?,?,0,1,'executed',?)""",
                             (aid, incident_id, _now(), step["action_type"],
                              step["target"], json.dumps(res["result"])))
                executed.append(step["action_type"])
        out = {"executed": executed, "awaiting_approval": queued}
        _audit(conn, incident_id, self.name, {"n": len(plan["action_plan"])}, out,
               int((time.time() - t0) * 1000))
        return out


# --------------------------------------------------------------------------- #
class Orchestrator:
    """Runs all agents over every new correlated cluster."""

    def __init__(self):
        self.triage = TriageAgent()
        self.classifier = ClassifierAgent()
        self.rca = RCAAgent()
        self.priority = PriorityAgent()
        self.planner = RemediationPlannerAgent()
        self.fixer = KnowledgeFixAgent()
        self.ticketing = TicketingAgent()
        self.executor = AutoExecutorAgent()

    def run_once(self) -> list[dict]:
        conn = _conn()
        clusters = self.triage.run(conn)
        results = []
        for cl in clusters:
            incident_id = "I" + uuid.uuid4().hex[:10]
            cls = self.classifier.run(conn, cl, incident_id)
            rca = self.rca.run(conn, cl, cls, incident_id)
            prio = self.priority.run(conn, cl, cls, incident_id)
            plan = self.planner.run(conn, cls, incident_id)
            fix = self.fixer.run(conn, cls, incident_id)
            tick = self.ticketing.run(conn, cl, cls, prio, rca, incident_id)
            execu = self.executor.run(conn, plan, incident_id)

            status = "awaiting-approval" if execu["awaiting_approval"] else "auto-remediating"
            conn.execute("""INSERT INTO incidents (incident_id, created_ts, site,
                alert_id, catalog_id, catalog_confidence, predicted_priority,
                triage_label, rca_summary, next_automated_action, next_human_action,
                permanent_fix, rag_citations, ticket_number, status)
                VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                         (incident_id, _now(), cl["site"], cl["alert_id"],
                          cls["catalog_id"], cls["confidence"], prio["predicted_priority"],
                          prio["triage_label"], rca["rca_summary"],
                          plan["next_automated_action"], plan["next_human_action"],
                          fix["permanent_fix"], json.dumps(rca["citations"]),
                          tick["ticket_number"], status))
            conn.execute("UPDATE correlated_alerts SET status='materialized' WHERE alert_id=?",
                         (cl["alert_id"],))
            conn.commit()
            results.append({"incident_id": incident_id, "site": cl["site"],
                            "issue": cls["issue"], "confidence": cls["confidence"],
                            "priority": prio["predicted_priority"],
                            "ticket": tick["ticket_number"],
                            "dedup_ratio": cl["dedup_ratio"],
                            "executed": execu["executed"],
                            "awaiting_approval": execu["awaiting_approval"]})
        conn.close()
        return results


if __name__ == "__main__":
    for r in Orchestrator().run_once():
        print(f"[{r['priority']}] {r['issue']:34} @ {r['site']:11} "
              f"ticket={r['ticket']} conf={r['confidence']:.2f} "
              f"noise-cut={r['dedup_ratio']*100:.0f}% auto={r['executed']}")
