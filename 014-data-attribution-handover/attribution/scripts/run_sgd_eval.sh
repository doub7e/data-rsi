#!/bin/bash
# B300 job (vllm image): loop-rate evaluation of one-step SGD S_round(eta) for one arm (runs/sgd-adam-step-eval/<arm>).
# Builds the bf16 checkpoint in the pod (scripts/sgd_adam_step.py build; /scratch is nearly full, so the 16 GB model lives
# on pod-local disk only), serves it with the evaluation settings of scripts/serve_audit_eval.sh (chatml harness), and
# resamples the 21 held-out + 12 in-sample contexts (scripts/resample.py, same plan as runs/loop-hzstep-eval).
#   $1 = arm, $2 = eta
set -euo pipefail
root=/scratch/cvlab/home/shuli/data-rsi/012-lorif-agent-audit
cd "$root"
arm="$1"; eta="$2"; run="sgd-adam-step-eval/$arm"
export PYTHONPATH="$root/assets/lorif/src:$root/scripts:/scratch/cvlab/home/shuli/data-rsi/qwen_math_fd_reliability_20261108/runtime/pyarrow"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=3
export TBV2_AUDIT_CONFIG=configs/tbv2-completion-audit.json PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p "runs/$run/attempts"
log="runs/$run/attempts/$(hostname)-$(date -u +%Y%m%dT%H%M%SZ)"
test -f "runs/$run/resample-plan.json"
out=/tmp/sgd-$arm
df -h /tmp | tee "$log.build.log"
python3 -u scripts/sgd_adam_step.py build "$arm" "$eta" "$out" 2>&1 | tee -a "$log.build.log"
test -f "$out/model.safetensors.index.json"
export VLLM_CACHE_ROOT=/tmp/lorif-eval-vllm VLLM_CONFIG_ROOT=/tmp/lorif-eval-config XDG_CACHE_HOME=/tmp/lorif-eval-cache
export TRITON_CACHE_DIR=/tmp/lorif-eval-triton
echo "SERVE harness=chatml model=$out" > "$log.server.log"
python3 -m vllm.entrypoints.openai.api_server \
    --model "$out" --served-model-name lorif-audit-coldstart-8b \
    --host 0.0.0.0 --port 8000 --dtype bfloat16 --tensor-parallel-size 1 \
    --max-model-len 40960 --max-num-seqs "${MAX_NUM_SEQS:-128}" --gpu-memory-utilization 0.90 \
    --enable-prefix-caching --generation-config auto \
    --override-generation-config '{"max_new_tokens":16384}' --chat-template "$root/configs/chatml-train-format.jinja" \
    >> "$log.server.log" 2>&1 &
server=$!
trap 'kill $server 2>/dev/null || true' EXIT
for i in $(seq 1 120); do
  if python3 -c "import urllib.request;urllib.request.urlopen('http://127.0.0.1:8000/v1/models',timeout=5)" 2>/dev/null; then break; fi
  kill -0 $server 2>/dev/null || { echo "server died"; tail -50 "$log.server.log"; exit 1; }
  sleep 10
done
export AUDIT_API_BASE=http://127.0.0.1:8000/v1 RESAMPLE_CONCURRENCY="${RESAMPLE_CONCURRENCY:-128}"
python3 -u scripts/resample.py "$run" 2>&1 | tee "$log.client.log"
