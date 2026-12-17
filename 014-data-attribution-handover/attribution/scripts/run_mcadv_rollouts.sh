#!/bin/bash
# B300 job (vllm image): serve the released checkpoint (chatml harness, as runs/loop-resample) and run one shard of the
# checkpoint rollouts of runs/loop-mcadv (scripts/mcadv_rollouts.py).   $1 = shard, $2 = n_shards
set -euo pipefail
root=/scratch/cvlab/home/shuli/data-rsi/012-lorif-agent-audit
cd "$root"
mkdir -p runs/loop-mcadv/attempts
log="runs/loop-mcadv/attempts/rollouts-$1of$2-$(hostname)-$(date -u +%Y%m%dT%H%M%SZ)"
export MAX_NUM_SEQS="${MAX_NUM_SEQS:-128}"
bash scripts/serve_audit_eval.sh chatml > "$log.server.log" 2>&1 &
server=$!
trap 'kill $server 2>/dev/null || true' EXIT
for i in $(seq 1 120); do
  if python3 -c "import urllib.request;urllib.request.urlopen('http://127.0.0.1:8000/v1/models',timeout=5)" 2>/dev/null; then break; fi
  kill -0 $server 2>/dev/null || { echo "server died"; tail -50 "$log.server.log"; exit 1; }
  sleep 10
done
export AUDIT_API_BASE=http://127.0.0.1:8000/v1 RESAMPLE_CONCURRENCY="${RESAMPLE_CONCURRENCY:-128}" PYTHONPATH="$root/scripts"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export MODEL_PATH="$root/$(python3 -c 'import json; print(json.load(open("runs/assets/result.json"))["model_path"])')"
python3 -u scripts/mcadv_rollouts.py "$1" "$2" 2>&1 | tee "$log.client.log"
