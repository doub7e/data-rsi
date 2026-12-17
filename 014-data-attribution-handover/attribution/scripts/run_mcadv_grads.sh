#!/bin/bash
# B300 job (vllm image, profile trajectory-b300): per-segment query gradients of runs/loop-mcadv (scripts/mcadv_grads.py:
# sampling-policy 'pi_seg<k>' and T=1 'nll_seg<k>' sums), then the same 32K-index solve as every other loop probe
# (scripts/rescore_index.py loop-mcadv loop-mcadv-32k --index 32k --rows all) once every shard's gradients exist.
# $1 = shard, $2 = n_shards; the shard that finds all gradient files present runs the scoring.
set -euo pipefail
root=/scratch/cvlab/home/shuli/data-rsi/012-lorif-agent-audit
cd "$root"
export PYTHONPATH="$root/assets/lorif/src:$root/scripts:/scratch/cvlab/home/shuli/data-rsi/qwen_math_fd_reliability_20261108/runtime/pyarrow"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=3
export TBV2_AUDIT_CONFIG=configs/tbv2-completion-audit.json PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p runs/loop-mcadv/attempts runs/loop-mcadv-32k/attempts
log="runs/loop-mcadv/attempts/grads-$1of$2-$(hostname)-$(date -u +%Y%m%dT%H%M%SZ).log"
python3 -u scripts/mcadv_grads.py "$1" "$2" 2>&1 | tee -a "$log"
n=$(python3 -c 'import json; print(len(json.load(open("runs/loop-mcadv/query-pack.json"))["samples"]))')
have=$(ls runs/loop-mcadv/grads-b300/*.json 2>/dev/null | wc -l)
if [ "$have" -lt "$n" ]; then echo "gradients $have/$n: another shard will score"; exit 0; fi
exec 9>runs/loop-mcadv-32k/score.lock
flock -n 9 || { echo "scoring already running in another shard"; exit 0; }
if [ -f runs/loop-mcadv-32k/scores-b300.npz ]; then echo "already scored"; exit 0; fi
log2="runs/loop-mcadv-32k/attempts/score-$(hostname)-$(date -u +%Y%m%dT%H%M%SZ).log"
python3 -u scripts/rescore_index.py loop-mcadv loop-mcadv-32k --index 32k --rows all 2>&1 | tee -a "$log2"
echo SCORED | tee -a "$log2"
