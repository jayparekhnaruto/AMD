"""
init_db.py — create the SQLite database and seed the 25-row incident catalog.

    python db/init_db.py            # creates db/noc.db
"""
import json
import os
import sqlite3

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DB_PATH = os.path.join(ROOT, "db", "noc.db")
SCHEMA = os.path.join(ROOT, "db", "schema.sql")
MATRIX = os.path.join(ROOT, "data", "incident_matrix.json")


def get_conn(path: str = DB_PATH) -> sqlite3.Connection:
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA foreign_keys=ON;")
    return conn


def main() -> None:
    fresh = not os.path.exists(DB_PATH)
    conn = get_conn()
    with open(SCHEMA, "r", encoding="utf-8") as f:
        conn.executescript(f.read())

    with open(MATRIX, "r", encoding="utf-8") as f:
        rows = json.load(f)

    conn.execute("DELETE FROM incident_catalog;")
    for r in rows:
        conn.execute(
            """INSERT INTO incident_catalog
               (id, issue, type, symptoms, business_impact, likely_rca,
                next_automated_action, next_human_action, ticket_priority,
                triage, noise_reduction, algorithm, permanent_fix)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (r["id"], r["issue"], r["type"], r["symptoms"], r["business_impact"],
             r["likely_rca"], r["next_automated_action"], r["next_human_action"],
             r["ticket_priority"], r["triage"], r["noise_reduction"],
             r["algorithm"], r["permanent_fix"]),
        )
    conn.commit()
    n = conn.execute("SELECT COUNT(*) AS c FROM incident_catalog").fetchone()["c"]
    conn.close()
    print(f"{'Created' if fresh else 'Refreshed'} {DB_PATH}; catalog rows = {n}")


if __name__ == "__main__":
    main()
