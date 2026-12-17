#!/bin/bash
# Serve the released ColdStart checkpoint for evaluation.
#   $1 = harness: chatml (training-format history, no reasoning parser)
#                 qwen3parser (stock Qwen3 template + vLLM qwen3 reasoning parser)
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
cd "$root"
harness="$1"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4
export VLLM_CACHE_ROOT=/tmp/lorif-eval-vllm VLLM_CONFIG_ROOT=/tmp/lorif-eval-config XDG_CACHE_HOME=/tmp/lorif-eval-cache
export TRITON_CACHE_DIR=/tmp/lorif-eval-triton
model="${MODEL_DIR:-$(python3 -c 'import json; print(json.load(open("runs/assets/result.json"))["model_path"])')}"
extra=()
case "$harness" in
  chatml) extra=(--chat-template "$root/configs/chatml-train-format.jinja") ;;
  qwen3parser) extra=(--reasoning-parser qwen3) ;;
  *) echo "unknown harness $harness"; exit 2 ;;
esac
echo "SERVE harness=$harness model=$model"
exec python3 -m vllm.entrypoints.openai.api_server \
    --model "$root/$model" --served-model-name lorif-audit-coldstart-8b \
    --host 0.0.0.0 --port 8000 --dtype bfloat16 --tensor-parallel-size 1 \
    --max-model-len 40960 --max-num-seqs "${MAX_NUM_SEQS:-48}" --gpu-memory-utilization 0.90 \
    --enable-prefix-caching --generation-config auto \
    --override-generation-config '{"max_new_tokens":16384}' "${extra[@]}"
