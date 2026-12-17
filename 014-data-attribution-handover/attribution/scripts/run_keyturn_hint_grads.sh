#!/bin/bash
# B300 job (vllm image, profile trajectory-b300): gradients of the hint-elicited positives of runs/keyturn-hint under
# the original prompts (scripts/mcadv_grads.py with run keyturn-hint), then the 32K-index solve
# (scripts/rescore_index.py keyturn-hint keyturn-hint-32k --index 32k --rows all).  Waits (at most 4 h) for the pack.
# $1 = shard, $2 = n_shards.
set -euo pipefail
root=/scratch/cvlab/home/shuli/data-rsi/012-lorif-agent-audit
cd "$root"
for i in $(seq 1 480); do [ -f runs/keyturn-hint/query-pack.json ] && break; sleep 30; done
test -f runs/keyturn-hint/query-pack.json
sleep 5
export PYTHONPATH="$root/assets/lorif/src:$root/scripts:/scratch/cvlab/home/shuli/data-rsi/qwen_math_fd_reliability_20261108/runtime/pyarrow"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=3
export TBV2_AUDIT_CONFIG=configs/tbv2-completion-audit.json PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p runs/keyturn-hint/attempts runs/keyturn-hint-32k/attempts
log="runs/keyturn-hint/attempts/grads-$1of$2-$(hostname)-$(date -u +%Y%m%dT%H%M%SZ).log"
python3 -u scripts/mcadv_grads.py "$1" "$2" keyturn-hint 2>&1 | tee -a "$log"
n=$(python3 -c 'import json; print(len(json.load(open("runs/keyturn-hint/query-pack.json"))["samples"]))')
have=$(ls runs/keyturn-hint/grads-b300/*.json 2>/dev/null | wc -l)
if [ "$have" -lt "$n" ]; then echo "gradients $have/$n: another shard will score"; exit 0; fi
exec 9>runs/keyturn-hint-32k/score.lock
flock -n 9 || { echo "scoring already running in another shard"; exit 0; }
if [ -f runs/keyturn-hint-32k/scores-b300.npz ]; then echo "already scored"; exit 0; fi
log2="runs/keyturn-hint-32k/attempts/score-$(hostname)-$(date -u +%Y%m%dT%H%M%SZ).log"
python3 -u scripts/rescore_index.py keyturn-hint keyturn-hint-32k --index 32k --rows all 2>&1 | tee -a "$log2"
echo SCORED | tee -a "$log2"
