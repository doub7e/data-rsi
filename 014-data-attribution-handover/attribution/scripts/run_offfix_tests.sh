#!/usr/bin/env bash
# RunAI CPU entry (data-rsi-sft image): unit tests of traj_grpo.py v2 (objectives grpo_fix / sft) in $1 (a run's code dir).
set -euo pipefail
cd "/scratch/cvlab/home/shuli/data-rsi/012-lorif-agent-audit/runs/$1/code"
export PATH="/opt/sft/bin:$PATH" PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 python -u test_traj_grpo.py 2>&1 | tee "../attempts/unittest-$(hostname)-$(date -u +%H%M%S).log"
