#!/usr/bin/env bash
# ===========================================================================
# llm/serve_vllm_rocm.sh  (component 4 — local LLM on AMD MI300X)
# ---------------------------------------------------------------------------
# Serves an OpenAI-compatible endpoint from a local model on the MI300X using
# vLLM's ROCm backend. The MI300X's 192 GB HBM3 comfortably hosts a 70B model
# in fp16 (~140 GB) with room for KV cache, or several smaller models.
#
# Prereqs (run once, in the lab):
#   docker pull rocm/vllm:latest          # AMD-maintained vLLM+ROCm image
# MI300X arch is gfx942.
# ===========================================================================
set -euo pipefail

MODEL="${MODEL:-meta-llama/Llama-3.1-70B-Instruct}"   # base model
ADAPTER="${ADAPTER:-}"                                 # optional LoRA adapter dir
PORT="${PORT:-8001}"
TP="${TP:-1}"                                          # tensor-parallel GPUs

# ROCm / MI300X environment
export HIP_VISIBLE_DEVICES="${HIP_VISIBLE_DEVICES:-0}"
export PYTORCH_ROCM_ARCH="gfx942"
export VLLM_USE_TRITON_FLASH_ATTN=1

ARGS=(
  --model "$MODEL"
  --port "$PORT"
  --tensor-parallel-size "$TP"
  --dtype float16
  --gpu-memory-utilization 0.92
  --max-model-len 8192
  --served-model-name noc-copilot
)

# Hot-load the fine-tuned NOC LoRA adapter without merging (vLLM multi-LoRA).
if [[ -n "$ADAPTER" ]]; then
  ARGS+=(--enable-lora --lora-modules "noc-lora=${ADAPTER}")
fi

echo ">> Serving ${MODEL} ${ADAPTER:+(+LoRA ${ADAPTER})} on ROCm/MI300X :${PORT}"
echo ">> OpenAI-compatible base_url = http://localhost:${PORT}/v1"

# Inside the rocm/vllm container:
exec python -m vllm.entrypoints.openai.api_server "${ARGS[@]}"

# Smoke test from another shell:
#   curl http://localhost:8001/v1/chat/completions -H 'Content-Type: application/json' \
#     -d '{"model":"noc-copilot","messages":[{"role":"user","content":"BGP neighbor down, prefixes missing. RCA?"}]}'
