#!/bin/bash
# B300 job (vllm image): forward-only hidden-state extraction for runs/loop-critic (scripts/critic_probe.py extract).
set -euo pipefail
root=/scratch/cvlab/home/shuli/data-rsi/012-lorif-agent-audit
cd "$root"
export PYTHONPATH="$root/scripts" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p runs/loop-critic/attempts
log="runs/loop-critic/attempts/extract-$(hostname)-$(date -u +%Y%m%dT%H%M%SZ).log"
python3 -u scripts/critic_probe.py extract 2>&1 | tee -a "$log"
