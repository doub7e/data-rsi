#!/bin/bash
# GPU job (vllm image): hint-elicited resampling of the key turns (scripts/keyturn_hint.py sample).
set -euo pipefail
root=/scratch/cvlab/home/shuli/data-rsi/012-lorif-agent-audit
cd "$root"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4
export VLLM_CACHE_ROOT=/tmp/lorif-kh-vllm VLLM_CONFIG_ROOT=/tmp/lorif-kh-config XDG_CACHE_HOME=/tmp/lorif-kh-cache
export TRITON_CACHE_DIR=/tmp/lorif-kh-triton
export PYTHONPATH="$root/scripts"
mkdir -p runs/keyturn-hint/attempts
python3 -u scripts/keyturn_hint.py sample 2>&1 | tee -a "runs/keyturn-hint/attempts/sample-$(hostname)-$(date -u +%Y%m%dT%H%M%SZ).log"
