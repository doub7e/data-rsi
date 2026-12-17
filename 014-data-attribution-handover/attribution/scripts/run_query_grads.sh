#!/bin/bash
# B300 job (vllm image, profile trajectory-b300): query gradients of runs/<run>/query-pack.json (scripts/mcadv_grads.py;
# scopes as listed per sample), then the 32K-index solve of every probe into runs/<dest>
# (scripts/rescore_index.py <run> <dest> --index 32k --rows all) once every shard's gradients exist.
# $1 = run, $2 = dest, $3 = shard, $4 = n_shards; the shard that finds all gradient files present runs the scoring.
set -euo pipefail
run=$1; dest=$2; shard=$3; nsh=$4
root=/scratch/cvlab/home/shuli/data-rsi/012-lorif-agent-audit
cd "$root"
test -f "runs/$run/query-pack.json"
export PYTHONPATH="$root/assets/lorif/src:$root/scripts:/scratch/cvlab/home/shuli/data-rsi/qwen_math_fd_reliability_20261108/runtime/pyarrow"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=3
export TBV2_AUDIT_CONFIG=configs/tbv2-completion-audit.json PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p "runs/$run/attempts" "runs/$dest/attempts"
log="runs/$run/attempts/grads-${shard}of${nsh}-$(hostname)-$(date -u +%Y%m%dT%H%M%SZ).log"
python3 -u scripts/mcadv_grads.py "$shard" "$nsh" "$run" 2>&1 | tee -a "$log"
n=$(python3 -c "import json; print(len(json.load(open('runs/$run/query-pack.json'))['samples']))")
have=$(ls "runs/$run/grads-b300/"*.json 2>/dev/null | wc -l)
if [ "$have" -lt "$n" ]; then echo "gradients $have/$n: another shard will score"; exit 0; fi
exec 9>"runs/$dest/score.lock"
flock -n 9 || { echo "scoring already running in another shard"; exit 0; }
if [ -f "runs/$dest/scores-b300.npz" ]; then echo "already scored"; exit 0; fi
log2="runs/$dest/attempts/score-$(hostname)-$(date -u +%Y%m%dT%H%M%SZ).log"
python3 -u scripts/rescore_index.py "$run" "$dest" --index 32k --rows all 2>&1 | tee -a "$log2"
echo SCORED | tee -a "$log2"
