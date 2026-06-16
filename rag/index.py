"""
rag/index.py  (components 9 & 10 — RAG trained on network data, stored in SQLite)
-------------------------------------------------------------------
Builds a retrieval index over the 25-row incident matrix (one rich chunk per
field-group per incident) and serves top-k grounding for the RCA / fix agents.

Embedding backend is pluggable:
  * EMBEDDER=st  -> sentence-transformers (run on the MI300X GPU in the lab)
  * EMBEDDER=tfidf (default) -> no downloads, deterministic, air-gap friendly

Vectors are persisted in SQLite (rag_chunks table) so RAG lives in the same DB.

    python rag/index.py --build
    python rag/index.py --query "bgp neighbor down, prefixes missing"
"""
from __future__ import annotations
import argparse
import io
import json
import os
import sqlite3

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DB_PATH = os.path.join(ROOT, "db", "noc.db")
MATRIX = os.path.join(ROOT, "data", "incident_matrix.json")
EMBEDDER = os.environ.get("EMBEDDER", "tfidf")


# --------------------------------------------------------------------------- #
# Pluggable embedder
# --------------------------------------------------------------------------- #
class Embedder:
    def __init__(self, backend: str = EMBEDDER):
        self.backend = backend
        self._st = None
        self._tfidf = None

    def fit(self, corpus: list[str]) -> None:
        if self.backend == "st":
            from sentence_transformers import SentenceTransformer
            self._st = SentenceTransformer("all-MiniLM-L6-v2")  # GPU on MI300X
        else:
            from sklearn.feature_extraction.text import TfidfVectorizer
            self._tfidf = TfidfVectorizer(max_features=512, ngram_range=(1, 2))
            self._tfidf.fit(corpus)

    def encode(self, texts: list[str]) -> np.ndarray:
        if self.backend == "st":
            v = self._st.encode(texts, normalize_embeddings=True)
            return np.asarray(v, dtype=np.float32)
        v = self._tfidf.transform(texts).toarray().astype(np.float32)
        n = np.linalg.norm(v, axis=1, keepdims=True)
        return v / np.clip(n, 1e-9, None)

    def save(self, path: str) -> None:
        if self.backend == "tfidf":
            import joblib
            joblib.dump(self._tfidf, path)

    def load(self, path: str) -> None:
        if self.backend == "st":
            from sentence_transformers import SentenceTransformer
            self._st = SentenceTransformer("all-MiniLM-L6-v2")
        else:
            import joblib
            self._tfidf = joblib.load(path)


def _to_blob(v: np.ndarray) -> bytes:
    buf = io.BytesIO()
    np.save(buf, v.astype(np.float32))
    return buf.getvalue()


def _from_blob(b: bytes) -> np.ndarray:
    return np.load(io.BytesIO(b))


# --------------------------------------------------------------------------- #
def _chunks_for(row: dict) -> list[dict]:
    """Each incident yields a few focused chunks (better recall than one blob)."""
    base = f"[{row['type']}] {row['issue']}."
    return [
        {"catalog_id": row["id"], "field": "symptoms",
         "text": f"{base} Symptoms/signals: {row['symptoms']}. Triage: {row['triage']}."},
        {"catalog_id": row["id"], "field": "rca",
         "text": f"{base} Likely root cause: {row['likely_rca']}. "
                 f"Business impact: {row['business_impact']}."},
        {"catalog_id": row["id"], "field": "actions",
         "text": f"{base} Next automated action: {row['next_automated_action']}. "
                 f"Next human action: {row['next_human_action']}. "
                 f"Ticket priority: {row['ticket_priority']}."},
        {"catalog_id": row["id"], "field": "fix",
         "text": f"{base} Algorithm: {row['algorithm']}. "
                 f"Permanent fix: {row['permanent_fix']}."},
    ]


def build() -> None:
    with open(MATRIX, "r", encoding="utf-8") as f:
        matrix = json.load(f)
    chunks = [c for row in matrix for c in _chunks_for(row)]

    emb = Embedder()
    emb.fit([c["text"] for c in chunks])
    vecs = emb.encode([c["text"] for c in chunks])
    emb.save(os.path.join(ROOT, "rag", "tfidf_rag.joblib"))

    conn = sqlite3.connect(DB_PATH)
    conn.execute("""CREATE TABLE IF NOT EXISTS rag_chunks (
        chunk_id INTEGER PRIMARY KEY AUTOINCREMENT,
        catalog_id INTEGER, field TEXT, text TEXT, vector BLOB, backend TEXT)""")
    conn.execute("DELETE FROM rag_chunks;")
    for c, v in zip(chunks, vecs):
        conn.execute(
            "INSERT INTO rag_chunks (catalog_id, field, text, vector, backend) "
            "VALUES (?,?,?,?,?)",
            (c["catalog_id"], c["field"], c["text"], _to_blob(v), EMBEDDER))
    conn.commit()
    n = conn.execute("SELECT COUNT(*) FROM rag_chunks").fetchone()[0]
    conn.close()
    print(f"indexed {n} chunks (backend={EMBEDDER}) into rag_chunks")


def query(text: str, k: int = 4) -> list[dict]:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    rows = conn.execute("SELECT catalog_id, field, text, vector, backend "
                        "FROM rag_chunks").fetchall()
    conn.close()
    if not rows:
        raise RuntimeError("RAG index empty — run: python rag/index.py --build")
    backend = rows[0]["backend"]
    emb = Embedder(backend)
    emb.load(os.path.join(ROOT, "rag", "tfidf_rag.joblib"))
    q = emb.encode([text])[0]
    mat = np.vstack([_from_blob(r["vector"]) for r in rows])
    sims = mat @ q
    top = np.argsort(-sims)[:k]
    return [{"catalog_id": rows[i]["catalog_id"], "field": rows[i]["field"],
             "score": float(sims[i]), "text": rows[i]["text"]} for i in top]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--query", type=str)
    ap.add_argument("--k", type=int, default=4)
    args = ap.parse_args()
    if args.build:
        build()
    if args.query:
        for r in query(args.query, args.k):
            print(f"  [{r['score']:.3f}] #{r['catalog_id']:2} {r['field']:9} {r['text'][:90]}")


if __name__ == "__main__":
    main()
