#!/bin/bash
# GPU batch job: offline same-prefix resampling, one generate call (scripts/resample_offline_once.py).  $1 = run id
set -euo pipefail
root=/scratch/cvlab/home/shuli/data-rsi/012-lorif-agent-audit
cd "$root"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4
export VLLM_CACHE_ROOT=/tmp/lorif-rs-vllm VLLM_CONFIG_ROOT=/tmp/lorif-rs-config XDG_CACHE_HOME=/tmp/lorif-rs-cache
export TRITON_CACHE_DIR=/tmp/lorif-rs-triton
export PYTHONPATH="$root/scripts"
mkdir -p "runs/$1/attempts"
python3 -u scripts/resample_offline_once.py "$1" 2>&1 | tee -a "runs/$1/attempts/$(hostname)-$(date -u +%Y%m%dT%H%M%SZ).log"
