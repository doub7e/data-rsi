#!/bin/bash
# GPU batch job (vLLM image, HF transformers inside): per-position close log-probs, scripts/loop_hazard.py.  $1 set, $2 worker, $3 n_workers
set -euo pipefail
root=/scratch/cvlab/home/shuli/data-rsi/012-lorif-agent-audit
cd "$root"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=8 PYTHONPATH="$root/scripts"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p runs/loop-hazard/attempts
python3 -u scripts/loop_hazard.py "$1" "$2" "$3" 2>&1 | tee -a "runs/loop-hazard/attempts/$(hostname)-$1-w$2-$(date -u +%Y%m%dT%H%M%SZ).log"
