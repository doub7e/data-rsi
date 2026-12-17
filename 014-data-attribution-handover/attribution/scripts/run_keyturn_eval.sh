#!/bin/bash
# GPU job (vllm image): key-turn resampling with one arm checkpoint of runs/keyturn-arms.  $1 = arm; env MODEL_DIR.
set -euo pipefail
root=/scratch/cvlab/home/shuli/data-rsi/012-lorif-agent-audit
cd "$root"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4
export VLLM_CACHE_ROOT=/tmp/lorif-kt-vllm VLLM_CONFIG_ROOT=/tmp/lorif-kt-config XDG_CACHE_HOME=/tmp/lorif-kt-cache
export TRITON_CACHE_DIR=/tmp/lorif-kt-triton
export PYTHONPATH="$root/scripts"
mkdir -p runs/keyturn-arms-eval/attempts
python3 -u scripts/keyturn_eval.py "$1" 2>&1 | tee -a "runs/keyturn-arms-eval/attempts/$1-$(hostname)-$(date -u +%Y%m%dT%H%M%SZ).log"
