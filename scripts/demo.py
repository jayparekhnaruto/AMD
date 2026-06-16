"""
scripts/demo.py  — one-command end-to-end demo
-------------------------------------------------------------------
Builds everything from scratch and drives a full incident lifecycle WITHOUT
needing the web servers running (talks to the pipeline + DB directly):

    python scripts/demo.py

Steps: reset DB -> (re)build dataset+models+RAG if missing -> inject several
correlated alarm bursts -> run the 8-agent pipeline -> print worked incidents,
the noise-reduction achieved, tickets raised, and which actions auto-executed
vs await approval. Use --full to also retrain models and rebuild the RAG index.
"""
from __future__ import annotations
import argparse
import os
import random
import sqlite3
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
DB = os.path.join(ROOT, "db", "noc.db")
PY = sys.executable

C = {"g": "\033[92m", "y": "\033[93m", "b": "\033[94m", "c": "\033[96m",
     "d": "\033[2m", "r": "\033[91m", "x": "\033[0m", "bold": "\033[1m"}


def sh(*a):
    print(f"{C['d']}$ {' '.join(a)}{C['x']}")
    subprocess.run(a, check=True, cwd=ROOT)


def reset_db():
    conn = sqlite3.connect(DB)
    for t in ["raw_events", "correlated_alerts", "incidents", "tickets",
              "agent_runs", "action_log"]:
        conn.execute(f"DELETE FROM {t}")
    conn.commit()
    conn.close()


def ensure_artifacts(full: bool):
    need = full or not os.path.exists(os.path.join(ROOT, "ml", "models", "incident_type_clf.joblib"))
    if not os.path.exists(DB):
        sh(PY, "db/init_db.py")
    if need:
        sh(PY, "ml/make_dataset.py")
        sh(PY, "ml/train.py")
        sh(PY, "rag/index.py")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", action="store_true", help="retrain models + rebuild RAG")
    ap.add_argument("--bursts", type=int, default=5)
    args = ap.parse_args()

    print(f"\n{C['bold']}{C['c']}NOC Agentic Copilot — end-to-end demo{C['x']}\n")
    ensure_artifacts(args.full)
    reset_db()

    from log_engine import generator as gen
    from agents.pipeline import Orchestrator

    matrix = gen.load_matrix()
    picks = random.sample(matrix, k=min(args.bursts, len(matrix)))
    print(f"{C['y']}Injecting {len(picks)} correlated alarm bursts "
          f"(+ background noise)…{C['x']}")
    total = 0
    for row in picks:
        ev = gen.generate_burst(row, noise=random.randint(3, 7))
        gen.write_batch(ev, DB)
        total += len(ev)
        print(f"  {C['d']}#{row['id']:>2} {row['issue'][:42]:42} → {len(ev):>2} raw events{C['x']}")
    print(f"  {total} raw events queued\n")

    print(f"{C['y']}Running the 8-agent pipeline…{C['x']}\n")
    results = Orchestrator().run_once()

    print(f"{C['bold']}Worked incidents{C['x']}")
    print(f"{C['d']}{'PRI':4}{'ISSUE':36}{'SITE':12}{'CONF':6}{'NOISE-CUT':10}"
          f"{'TICKET':22}ACTIONS{C['x']}")
    for r in results:
        col = C['r'] if r['priority'] == "P1" else C['y'] if r['priority'] == "P2" else C['b']
        auto = ",".join(r['executed']) or "-"
        wait = ("  " + C['y'] + "wait:" + ",".join(r['awaiting_approval']) + C['x']) if r['awaiting_approval'] else ""
        print(f"{col}{r['priority']:4}{C['x']}{r['issue'][:35]:36}{r['site']:12}"
              f"{r['confidence']*100:>4.0f}% {r['dedup_ratio']*100:>7.0f}%  "
              f"{C['c']}{r['ticket']:22}{C['x']}{C['g']}{auto}{C['x']}{wait}")

    conn = sqlite3.connect(DB)
    avg = conn.execute("SELECT AVG(dedup_ratio) FROM correlated_alerts").fetchone()[0] or 0
    ex = conn.execute("SELECT COUNT(*) FROM action_log WHERE status='executed'").fetchone()[0]
    wq = conn.execute("SELECT COUNT(*) FROM action_log WHERE status='awaiting-approval'").fetchone()[0]
    tk = conn.execute("SELECT COUNT(*) FROM tickets").fetchone()[0]
    conn.close()
    print(f"\n{C['bold']}Summary{C['x']}")
    print(f"  incidents worked      {C['c']}{len(results)}{C['x']}")
    print(f"  avg noise reduction   {C['g']}{avg*100:.0f}%{C['x']}")
    print(f"  actions auto-executed {C['g']}{ex}{C['x']}")
    print(f"  actions need approval {C['y']}{wq}{C['x']}")
    print(f"  tickets raised        {C['c']}{tk}{C['x']}")
    print(f"\n{C['d']}Start the web stack:  bash scripts/run_all.sh   "
          f"(dashboard → http://localhost:8002){C['x']}\n")


if __name__ == "__main__":
    main()
