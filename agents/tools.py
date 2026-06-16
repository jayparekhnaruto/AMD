"""
agents/tools.py  (component 1 — the capabilities agents call)
-------------------------------------------------------------------
Reusable tools shared by the deterministic pipeline AND the CrewAI crew:

  * ml_infer        -> incident-type, priority, KPI-anomaly (trained models)
  * rag_lookup      -> grounding chunks from the SQLite RAG index
  * NetworkDeviceAPI-> simulated read-only diagnostics + guarded state changes
  * ticketing       -> create a ticket in the incident portal (returns number)
  * plan_actions    -> turn the matrix 'next automated action' into concrete calls
"""
from __future__ import annotations
import json
import os
import random
import sys
import uuid
from datetime import datetime, timezone

import joblib
import numpy as np
from scipy.sparse import csr_matrix, hstack

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from rag.index import query as rag_query           # noqa: E402

MODELS = os.path.join(ROOT, "ml", "models")
_FS = json.load(open(os.path.join(MODELS, "feature_spec.json")))
METRIC_COLS = _FS["metric_cols"]
PRIORITY_COLS = _FS["priority_cols"]

_tfidf = joblib.load(os.path.join(MODELS, "tfidf.joblib"))
_mscale = joblib.load(os.path.join(MODELS, "metric_scaler.joblib"))
_type_clf = joblib.load(os.path.join(MODELS, "incident_type_clf.joblib"))
_pscale = joblib.load(os.path.join(MODELS, "priority_scaler.joblib"))
_prio_clf = joblib.load(os.path.join(MODELS, "priority_clf.joblib"))
_anom = joblib.load(os.path.join(MODELS, "kpi_anomaly.joblib"))


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


# --------------------------------------------------------------------------- #
# ML inference (component 3)
# --------------------------------------------------------------------------- #
def ml_classify_type(text: str, metrics: dict) -> tuple[int, float]:
    Xt = _tfidf.transform([text or ""])
    mvec = np.array([[metrics.get(k.replace("m_", ""), 0.0) for k in METRIC_COLS]])
    Xm = csr_matrix(_mscale.transform(mvec))
    X = hstack([Xt, Xm]).tocsr()
    proba = _type_clf.predict_proba(X)[0]
    idx = int(np.argmax(proba))
    return int(_type_clf.classes_[idx]), float(proba[idx])


def ml_predict_priority(metrics: dict, affected_sites: int,
                        affected_users: int, triage_rank: int) -> str:
    feats = [metrics.get(k.replace("m_", ""), 0.0) for k in METRIC_COLS]
    feats += [affected_sites, affected_users, triage_rank]
    return str(_prio_clf.predict(_pscale.transform([feats]))[0])


def ml_anomaly_score(metrics: dict) -> float:
    mvec = np.array([[metrics.get(k.replace("m_", ""), 0.0) for k in METRIC_COLS]])
    # higher = more anomalous
    return float(-_anom.score_samples(_mscale.transform(mvec))[0])


# --------------------------------------------------------------------------- #
# RAG (components 9 & 10)
# --------------------------------------------------------------------------- #
def rag_lookup(text: str, k: int = 4) -> list[dict]:
    return rag_query(text, k)


# --------------------------------------------------------------------------- #
# Simulated network-device API (component 3 — execute steps via device APIs)
# --------------------------------------------------------------------------- #
class NetworkDeviceAPI:
    """Stand-in for real NETCONF/RESTCONF/SNMP/controller integrations.
    READ_ONLY actions auto-execute; STATE_CHANGING actions need approval."""
    READ_ONLY = {"health_check", "interface_counters", "fetch_config",
                 "bgp_session_check", "route_table_diff", "sla_probe",
                 "path_test", "snmp_poll", "dns_health", "gslb_pool_health",
                 "netflow_topn", "arp_scan", "config_diff", "cert_check"}
    STATE_CHANGING = {"switch_traffic", "failover_dns", "qos_throttle",
                      "shutdown_port", "rollback_config", "restart_service",
                      "block_source", "quarantine_host", "rate_limit"}

    def call(self, action_type: str, target: str) -> dict:
        ok = random.random() > 0.05
        payload = {
            "action_type": action_type, "target": target, "ts": _now(),
            "ok": ok, "requires_approval": action_type in self.STATE_CHANGING,
        }
        # plausible diagnostic outputs for read-only calls
        samples = {
            "bgp_session_check": {"neighbors_down": random.randint(0, 2)},
            "interface_counters": {"crc": random.randint(0, 300), "flaps": random.randint(0, 18)},
            "sla_probe": {"latency_ms": round(random.uniform(8, 320), 1)},
            "dns_health": {"nxdomain_per_min": random.randint(0, 80)},
            "path_test": {"loss_pct": round(random.uniform(0, 30), 1)},
        }
        payload["result"] = samples.get(action_type, {"status": "ok" if ok else "error"})
        return payload


DEVICE = NetworkDeviceAPI()


def plan_actions(catalog_row: dict) -> list[dict]:
    """Translate the matrix 'next automated action' into concrete device calls.
    Always front-load read-only diagnostics; gate any state change on approval."""
    text = (catalog_row["next_automated_action"] or "").lower()
    target = f"{catalog_row['type']}"
    plan: list[dict] = []

    diag_map = [
        ("health", "health_check"), ("counter", "interface_counters"),
        ("config", "fetch_config"), ("bgp", "bgp_session_check"),
        ("route table", "route_table_diff"), ("sla probe", "sla_probe"),
        ("path test", "path_test"), ("snmp", "snmp_poll"),
        ("dns health", "dns_health"), ("gslb", "gslb_pool_health"),
        ("top ip", "netflow_topn"), ("arp", "arp_scan"),
        ("known-good config", "config_diff"), ("certificate", "cert_check"),
    ]
    for kw, act in diag_map:
        if kw in text:
            plan.append({"action_type": act, "target": target, "requires_approval": False})

    change_map = [
        ("switch", "switch_traffic"), ("shift traffic", "switch_traffic"),
        ("backup link", "switch_traffic"), ("failover to secondary", "failover_dns"),
        ("qos", "qos_throttle"), ("throttle", "qos_throttle"),
        ("rollback", "rollback_config"), ("restart", "restart_service"),
        ("shutdown port", "shutdown_port"), ("auto-shutdown", "shutdown_port"),
        ("block source", "block_source"), ("rate-limit", "rate_limit"),
        ("isolate", "quarantine_host"), ("quarantine", "quarantine_host"),
    ]
    for kw, act in change_map:
        if kw in text and not any(p["action_type"] == act for p in plan):
            plan.append({"action_type": act, "target": target, "requires_approval": True})

    if not plan:  # always have at least a health check
        plan.append({"action_type": "health_check", "target": target, "requires_approval": False})
    return plan


# --------------------------------------------------------------------------- #
# Ticketing (components 6 & 7) — call the incident portal API, else DB direct
# --------------------------------------------------------------------------- #
def create_ticket(title: str, priority: str, site: str, description: str,
                  incident_id: str, portal_url: str | None = None) -> str:
    portal_url = portal_url or os.environ.get("INCIDENT_PORTAL_URL",
                                              "http://localhost:8003")
    body = {"title": title, "priority": priority, "site": site,
            "description": description, "incident_id": incident_id,
            "source": "noc-copilot"}
    try:
        import requests
        r = requests.post(f"{portal_url}/api/tickets", json=body, timeout=5)
        r.raise_for_status()
        return r.json()["ticket_number"]
    except Exception:
        # offline fallback: write straight to the tickets table
        import sqlite3
        num = "INC" + datetime.now().strftime("%Y%m%d") + uuid.uuid4().hex[:6].upper()
        conn = sqlite3.connect(os.path.join(ROOT, "db", "noc.db"))
        conn.execute("""INSERT INTO tickets (ticket_number, created_ts, title,
                        priority, site, description, source, status, incident_id)
                        VALUES (?,?,?,?,?,?, 'noc-copilot','Open',?)""",
                     (num, _now(), title, priority, site, description, incident_id))
        conn.commit()
        conn.close()
        return num
