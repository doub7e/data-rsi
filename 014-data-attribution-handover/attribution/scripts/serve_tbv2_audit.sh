#!/bin/bash
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
cd "$root"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4
export VLLM_CACHE_ROOT=/tmp/lorif-tbv2-vllm VLLM_CONFIG_ROOT=/tmp/lorif-tbv2-config XDG_CACHE_HOME=/tmp/lorif-tbv2-cache
export TRITON_CACHE_DIR=/tmp/lorif-tbv2-triton
max_output="${1:-16384}"
case "$max_output" in (*[!0-9]*|'') exit 2 ;; esac
model="$(python3 -c 'import json; print(json.load(open("runs/assets/result.json"))["model_path"])')"
python3 -m vllm.entrypoints.openai.api_server \
    --model "$root/$model" --served-model-name lorif-audit-coldstart-8b \
    --host 0.0.0.0 --port 8000 --dtype bfloat16 --tensor-parallel-size 1 \
    --max-model-len 32768 --max-num-seqs 8 --gpu-memory-utilization 0.84 \
    --enable-prefix-caching --reasoning-parser qwen3 --enforce-eager \
    --generation-config auto --override-generation-config "{\"max_new_tokens\":$max_output}"
