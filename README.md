# NOC Agentic Copilot — AGENTS_007

A multi-agent copilot for a Telecom Network Operations Center. It ingests alarms,
logs and KPIs, correlates the storm into a single incident, finds the root cause,
predicts priority, raises an ITSM ticket, executes safe remediation automatically,
and holds risky remediation for human approval — all grounded in a 25-incident
runbook via RAG and a locally-served, NOC-fine-tuned LLM on an **AMD MI300X**.

Built as a runnable reference implementation: FastAPI + CrewAI-style agents +
scikit-learn + SQLite + RAG + vLLM/ROCm. The pipeline runs end-to-end on CPU for
the demo and *upgrades* to the local LLM when the MI300X endpoint is online.

---

## The problem (from the brief)

> NOC teams are overwhelmed with alarms, causing delayed root cause analysis and
> SLA breaches. A multi-agent system ingests alarms, logs and KPIs, correlates
> events, identifies root cause, suggests remediation actions and also executes
> API calls to reset routers or perform simple fixes. Integrates with ITSM to
> automate ticketing and resolution workflows.

The 25-row **network incident matrix** (the uploaded Excel) is the ground-truth
knowledge base: each row carries symptoms, likely RCA, the next automated action,
the next human action, ticket/triage rules, the noise-reduction technique, the
algorithm to use, and the permanent fix. Every component below is driven by it.

---

## Architecture at a glance

```
  Log-generation engine ──POST /ingest──▶ raw_events (SQLite)
   (alarms + KPIs + noise)                      │
                                                ▼
                              ┌─────────────  Agent pipeline (CrewAI)  ─────────────┐
                              │ Triage → Classify → RCA → Priority → Remediation →  │
                              │ KnowledgeFix → Ticketing → AutoExecutor             │
                              └───────┬───────────────┬──────────────┬─────────────┘
                                      │               │              │
              RAG (SQLite vectors) ◀──┘   ML models ◀─┘   Network device API (sim)
              + local LLM (MI300X)         (sklearn)       read-only auto / gated
                                      │               │              │
                                      ▼               ▼              ▼
                                 incidents       action_log    ITSM incident portal
                                 (RCA/fix/        (executed /   (POST /api/tickets →
                                  citations)       awaiting)     ticket number)
                                      │
                                      ▼
                              NOC dashboard (component 8)
```

Two services:

| Service | Port | Role |
|---|---|---|
| `api/noc_api.py` | 8002 | Copilot backend + NOC dashboard (components 1, 2, 8) |
| `api/incident_portal.py` | 8003 | Independent ITSM ticket system (components 6, 7) |

They are deliberately separate processes that talk over HTTP, so the ITSM
integration is real rather than an in-process function call.

---

## How the 11 components map to the code

**1 — Agents at each step (CrewAI).**
`agents/pipeline.py` implements eight cooperating agents, each writing an audit
row to `agent_runs` for explainability: **TriageAgent** (correlate by site +
de-duplicate/suppress noise), **ClassifierAgent**, **RCAAgent**, **PriorityAgent**,
**RemediationPlannerAgent**, **KnowledgeFixAgent**, **TicketingAgent**,
**AutoExecutorAgent**. `agents/crew.py` wraps the same tools as a real CrewAI
`Crew` (Triage/RCA/Remediation/Ticketing agents) driven by the local vLLM model —
set `USE_CREWAI=1` to run that path in the lab. Shared capabilities live in
`agents/tools.py`.

**2 — Log-generation engine feeding the portal via API.**
`log_engine/generator.py` synthesizes realistic correlated alarm bursts per
incident type (one event per symptom signal + flapping duplicates + background
noise that must be suppressed). It can write straight to SQLite, POST to
`/ingest`, stream continuously, or replay all 25 incident types. The dashboard's
**Inject alarm burst** button calls `POST /simulate`, which uses this same engine.

**3 — Algorithms trained on historical incidents + auto-execution via device APIs.**
`ml/make_dataset.py` replays the generator to build `data/historical_incidents.csv`
(6,000 rows). `ml/train.py` trains three models into `ml/models/`:
- `incident_type_clf` — RandomForest over TF-IDF(signal text) + 12 scaled KPIs → which of the 25 incidents.
- `priority_clf` — predicts P1/P2/P3 from KPIs + affected sites/users + triage rank.
- `kpi_anomaly` — IsolationForest anomaly score over the KPI vector.

Execution goes through `NetworkDeviceAPI` in `agents/tools.py` — a stand-in for
NETCONF/RESTCONF/SNMP/controller calls. `plan_actions()` turns the matrix's
"next automated action" text into concrete device calls and tags each one:
**read-only diagnostics auto-execute; state-changing actions are approval-gated.**

> Note on accuracy: on the clean synthetic data the type classifier scores near
> 1.0. On real labelled tickets expect lower-but-useful numbers — the design
> leans on **confidence-gating** (low-confidence classifications still get a
> ticket and human triage) rather than blind trust.

**4 — The local LLM (on the MI300X).**
`llm/serve_vllm_rocm.sh` serves an OpenAI-compatible endpoint with vLLM's ROCm
backend (default `meta-llama/Llama-3.1-70B-Instruct`, `gfx942`, port 8001). The
192 GB HBM3 hosts a 70B model in fp16 (~140 GB) with room for KV cache.
`llm/client.py` is the client; `available()` health-checks the endpoint so the
pipeline degrades gracefully when it is down.

**5 — Fine-tuning the local LLM on Network NOC.**
`llm/build_finetune_dataset.py` turns the matrix into chat-format instruction
pairs (`data/noc_sft_train.jsonl` / `noc_sft_val.jsonl`). `llm/finetune_lora_rocm.py`
runs LoRA/QLoRA SFT (peft + trl + transformers) on the MI300X — an 8B base trains
in bf16 with full LoRA; use `--qlora` for a 70B base. The adapter is hot-loaded by
the serving script.

**6 — Simple incident-raising portal with an exposed API.**
`api/incident_portal.py` + `ui/incident_portal.html`: a ServiceNow/Remedy-style
ticket system of record. `POST /api/tickets` creates a ticket and returns its
number; `GET /api/tickets[/{n}]` and `PATCH` round it out. A human can also raise
a ticket from the form.

**7 — NOC auto-logs a ticket in the incident portal and gets the number.**
The **TicketingAgent** calls `create_ticket()` which POSTs to the portal's
`/api/tickets` and stores the returned `ticket_number` on the incident. Tickets
raised this way are tagged `source=noc-copilot` (vs `manual`) so the portal shows
who opened them. If the portal is unreachable it falls back to writing the ticket
directly, so the pipeline never blocks.

**8 — Portal showing automated next steps, RCA and the permanent fix per issue.**
`ui/noc_dashboard.html` (served at `http://localhost:8002/`): live incidents with
priority, confidence and ticket number; a detail panel with the RCA, the 7-stage
per-incident agent trace with timings, remediation actions (with **Approve & run**
for gated ones), the next human action, the permanent fix, and the RAG grounding
citations. KPI tiles show noise reduction, P1/P2 counts, actions auto-run, and
actions awaiting approval.

**9 — SQLite database + RAG trained on network data.**
`db/schema.sql` defines the catalog, raw events, correlated alerts, incidents,
tickets, agent_runs and action_log. `rag/index.py` chunks each incident into four
passages (symptoms / RCA / actions / fix = 100 chunks) and stores the vectors in a
`rag_chunks` table. Embeddings are pluggable: `EMBEDDER=tfidf` (default,
air-gap-friendly, no downloads) or `EMBEDDER=st` (sentence-transformers MiniLM on
the GPU).

**10 — Refer to RAG and the LLM for the solution.**
The **RCAAgent** retrieves the top-k chunks (`rag_lookup`) and, when the MI300X
endpoint is online, asks the local LLM to write a tight RCA *grounded only in the
retrieved runbook context*; otherwise it composes a deterministic RCA from the
matrix. Either way the incident records its RAG citations.

**11 — _(blank in the brief)_** — the eleventh requirement was cut off in the
prompt. See the open question at the bottom; the architecture has clean seams for
whatever it turns out to be (continuous streaming, SLA-breach prediction, a
closed-loop verify-after-remediate agent, multi-site topology correlation, etc.).

---

## Quick start

```bash
pip install -r requirements.txt

# one-command end-to-end demo (no servers needed; builds data+models+RAG if missing)
python scripts/demo.py --full          # --full retrains; omit to reuse artifacts

# or run the live web stack
bash scripts/run_all.sh
#   NOC dashboard   → http://localhost:8002/
#   Incident portal → http://localhost:8003/
# then click  Inject alarm burst  →  Run agent pipeline  (or "Auto-demo ▸")
```

### Point it at the MI300X (optional, upgrades the RCA narrative)

```bash
# in the rocm/vllm container on the lab box
bash llm/serve_vllm_rocm.sh            # serves :8001 as "noc-copilot"
# fine-tune first if you want NOC-specialized output:
python llm/build_finetune_dataset.py
python llm/finetune_lora_rocm.py --base meta-llama/Llama-3.1-8B-Instruct
# then export NOC_LLM_BASE / NOC_LLM_MODEL before launching the copilot
```

---

## Design choices worth calling out

- **Graceful degradation.** ML + RAG + the matrix always produce a complete
  incident; the LLM only *enriches* the RCA. The demo runs with zero GPU, and the
  same code gets sharper when the MI300X is online.
- **Human-in-the-loop by construction.** The split between auto-executing
  read-only diagnostics and approval-gated state changes is enforced in
  `NetworkDeviceAPI` and surfaced as an explicit approval button — the safety
  story for executing actions on a live network.
- **Everything is auditable.** Each agent step is persisted with its inputs,
  outputs and latency; every device call lands in `action_log`. The dashboard is
  just a view over that audit trail.
- **MI300X-native.** vLLM ROCm serving and LoRA/QLoRA fine-tuning are sized for
  the 192 GB HBM3 part (`gfx942`), the differentiator for this AMD–TCS case.

## Repository layout

```
noc-copilot/
├── data/        incident_matrix.json · historical_incidents.csv · SFT jsonl
├── db/          schema.sql · init_db.py · noc.db
├── log_engine/  generator.py                     (component 2)
├── ml/          make_dataset.py · train.py · models/   (component 3)
├── rag/         index.py                          (components 9,10)
├── llm/         serve_vllm_rocm.sh · finetune_lora_rocm.py · client.py · build_finetune_dataset.py  (4,5)
├── agents/      tools.py · pipeline.py · crew.py  (component 1)
├── api/         noc_api.py · incident_portal.py   (components 2,6,7,8)
├── ui/          noc_dashboard.html · incident_portal.html   (components 6,8)
└── scripts/     demo.py · run_all.sh
```
