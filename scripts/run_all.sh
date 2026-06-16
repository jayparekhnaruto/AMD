#!/usr/bin/env bash
# scripts/run_all.sh — launch both services (incident portal + NOC copilot).
# Dashboard:        http://localhost:8002/
# Incident portal:  http://localhost:8003/
set -e
cd "$(dirname "$0")/.."

export INCIDENT_PORTAL_URL="http://localhost:8003"
# point the copilot at your MI300X vLLM endpoint; if it's down the pipeline
# transparently falls back to deterministic RCA.
export NOC_LLM_BASE="${NOC_LLM_BASE:-http://localhost:8001/v1}"
export NOC_LLM_MODEL="${NOC_LLM_MODEL:-noc-copilot}"

echo "Starting incident portal on :8003 …"
uvicorn api.incident_portal:app --host 0.0.0.0 --port 8003 &
PORTAL_PID=$!
sleep 1
echo "Starting NOC copilot on :8002 …"
uvicorn api.noc_api:app --host 0.0.0.0 --port 8002 &
NOC_PID=$!

trap "echo; echo stopping…; kill $PORTAL_PID $NOC_PID 2>/dev/null" INT TERM
echo
echo "  NOC dashboard   → http://localhost:8002/"
echo "  Incident portal → http://localhost:8003/"
echo "  Ctrl-C to stop."
wait
