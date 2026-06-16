"""
ml/make_dataset.py  (component 3 — historical data)
-------------------------------------------------------------------
Replays the log engine to synthesize a labelled "historical incidents" dataset.
Each row = one correlated alarm cluster aggregated into features + ground-truth
labels (incident type 1..25 and operational priority P1/P2/P3).

    python ml/make_dataset.py --per-type 240
Produces: data/historical_incidents.csv
"""
from __future__ import annotations
import argparse
import json
import os
import random
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from log_engine.generator import generate_burst, load_matrix  # noqa: E402

METRIC_KEYS = ["latency_ms", "jitter_ms", "packet_loss_pct", "if_util_pct",
               "cpu_pct", "crc_errors", "bgp_neighbors_down", "ospf_neighbors_down",
               "signal_db", "syn_per_sec", "http_5xx_per_min", "flaps_5min"]


def triage_rank(triage: str) -> int:
    t = (triage or "").lower()
    if "critical" in t:
        return 3
    if "high" in t:
        return 2
    return 1


def synth_priority(row: dict, affected_sites: int, affected_users: int) -> str:
    """Ground-truth priority used to train the escalation model."""
    rank = triage_rank(row["triage"])
    base = {3: "P1", 2: "P2", 1: "P3"}[rank]
    order = ["P3", "P2", "P1"]
    i = order.index(base)
    if affected_sites >= 3 or affected_users >= 500:
        i = min(i + 1, 2)              # escalate
    if affected_users < 15 and rank <= 2:
        i = max(i - 1, 0)              # de-escalate tiny blast radius
    return order[i]


def aggregate_cluster(events: list[dict]) -> dict:
    """Collapse a burst into one feature row (this is what triage hands the ML stage)."""
    real = [e for e in events if e["catalog_hint"] != 0]
    signals = " ".join(sorted({e["signal"] for e in real}))
    msgs = " ".join(e["message"] for e in real)
    mets = {k: [] for k in METRIC_KEYS}
    for e in real:
        m = json.loads(e["metrics_json"] or "{}")
        for k in METRIC_KEYS:
            if k in m:
                mets[k].append(float(m[k]))
    agg = {f"m_{k}": (float(np.mean(v)) if v else 0.0) for k, v in mets.items()}
    agg["text"] = (signals + " " + msgs).lower()
    agg["event_count"] = len(events)
    agg["real_count"] = len(real)
    return agg


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-type", type=int, default=240)
    ap.add_argument("--seed", type=int, default=13)
    args = ap.parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)

    rows = []
    for row in load_matrix():
        for _ in range(args.per_type):
            ev = generate_burst(row, noise=random.randint(2, 7))
            agg = aggregate_cluster(ev)
            sites = random.choices([1, 1, 1, 2, 3, 5], k=1)[0]
            users = int(np.random.lognormal(4.0, 1.4))
            agg.update({
                "affected_sites": sites,
                "affected_users": users,
                "triage_rank": triage_rank(row["triage"]),
                "catalog_id": row["id"],
                "issue": row["issue"],
                "priority": synth_priority(row, sites, users),
            })
            rows.append(agg)

    df = pd.DataFrame(rows).sample(frac=1, random_state=args.seed).reset_index(drop=True)
    out = os.path.join(ROOT, "data", "historical_incidents.csv")
    df.to_csv(out, index=False)
    print(f"wrote {len(df)} historical incidents -> {out}")
    print("priority mix:", df["priority"].value_counts().to_dict())


if __name__ == "__main__":
    main()
