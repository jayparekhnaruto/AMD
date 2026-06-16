"""
llm/build_finetune_dataset.py  (component 5 — fine-tuning data)
-------------------------------------------------------------------
Turns the 25-row incident matrix into a NOC-domain instruction dataset
(chat format) for LoRA fine-tuning of the local LLM. Produces train/val JSONL.

    python llm/build_finetune_dataset.py
-> data/noc_sft_train.jsonl, data/noc_sft_val.jsonl
"""
from __future__ import annotations
import json
import os
import random

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MATRIX = os.path.join(ROOT, "data", "incident_matrix.json")

SYSTEM = ("You are the Telecom NOC Copilot. You triage network incidents, give "
          "concise root-cause analysis, recommend safe automated actions and the "
          "human follow-up, and propose a permanent fix. Always be specific and "
          "operationally actionable.")


def _msg(user: str, assistant: str) -> dict:
    return {"messages": [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": user},
        {"role": "assistant", "content": assistant},
    ]}


def pairs_for(row: dict) -> list[dict]:
    out = []
    out.append(_msg(
        f"Symptoms observed: {row['symptoms']}. Classify the incident type and give the likely root cause.",
        f"Incident type: {row['issue']} ({row['type']}).\n"
        f"Likely RCA: {row['likely_rca']}.\n"
        f"Business impact: {row['business_impact']}.\n"
        f"Suggested triage: {row['triage']}."))
    out.append(_msg(
        f"For a '{row['issue']}' incident, what automated remediation should the copilot run, and what should the human do next?",
        f"Automated action: {row['next_automated_action']}.\n"
        f"Human action: {row['next_human_action']}.\n"
        f"Ticket priority: {row['ticket_priority']}."))
    out.append(_msg(
        f"What is the recommended permanent fix for recurring '{row['issue']}' incidents, and which detection algorithm applies?",
        f"Detection approach: {row['algorithm']}.\n"
        f"Permanent fix: {row['permanent_fix']}."))
    out.append(_msg(
        f"Alarm batch from one site: {row['symptoms']}. Write a one-paragraph RCA summary an L1 engineer can act on.",
        f"This pattern indicates a '{row['issue']}' ({row['type']}) incident. "
        f"The most probable cause is: {row['likely_rca'].rstrip('.')}. "
        f"Impact is '{row['business_impact'].lower()}'. The copilot will {row['next_automated_action'][0].lower()}{row['next_automated_action'][1:].rstrip('.')}; "
        f"escalate to a human to {row['next_human_action'][0].lower()}{row['next_human_action'][1:]}."))
    return out


def main() -> None:
    with open(MATRIX, "r", encoding="utf-8") as f:
        matrix = json.load(f)
    data = [p for row in matrix for p in pairs_for(row)]
    random.seed(7)
    random.shuffle(data)
    cut = int(len(data) * 0.9)
    train, val = data[:cut], data[cut:]
    for name, rows in [("noc_sft_train.jsonl", train), ("noc_sft_val.jsonl", val)]:
        path = os.path.join(ROOT, "data", name)
        with open(path, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"wrote {len(rows):3} examples -> {path}")
    print("Tip: augment with anonymized historical ticket notes for production fine-tuning.")


if __name__ == "__main__":
    main()
