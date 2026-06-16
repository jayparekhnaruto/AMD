"""
llm/client.py  (component 4 — local LLM access for the agents)
-------------------------------------------------------------------
Thin OpenAI-compatible wrapper around the local vLLM endpoint on the MI300X.
If no endpoint is reachable, `available()` returns False and the agent pipeline
falls back to deterministic RAG+matrix synthesis, so the demo always runs.

Configure:  export NOC_LLM_BASE=http://localhost:8001/v1
            export NOC_LLM_MODEL=noc-copilot
"""
from __future__ import annotations
import os

BASE = os.environ.get("NOC_LLM_BASE", "http://localhost:8001/v1")
MODEL = os.environ.get("NOC_LLM_MODEL", "noc-copilot")
KEY = os.environ.get("NOC_LLM_KEY", "EMPTY")


def available() -> bool:
    try:
        import requests
        r = requests.get(BASE.rstrip("/").rsplit("/v1", 1)[0] + "/health", timeout=1.5)
        return r.status_code == 200
    except Exception:
        return False


def chat(system: str, user: str, temperature: float = 0.2,
         max_tokens: int = 512) -> str | None:
    """Return assistant text, or None if the local LLM is unreachable."""
    try:
        import requests
        r = requests.post(
            f"{BASE}/chat/completions",
            headers={"Authorization": f"Bearer {KEY}"},
            json={"model": MODEL, "temperature": temperature,
                  "max_tokens": max_tokens,
                  "messages": [{"role": "system", "content": system},
                               {"role": "user", "content": user}]},
            timeout=60)
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"].strip()
    except Exception:
        return None
