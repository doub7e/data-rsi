#!/bin/bash
# CPU job (data-rsi-sft image): score causal test 2 (scripts/loop_sft_qnorm_eval.py).
set -euo pipefail
root=/scratch/cvlab/home/shuli/data-rsi/012-lorif-agent-audit
cd "$root"
export PATH=/opt/sft/bin:$PATH PYTHONPATH="$root/scripts" OMP_NUM_THREADS=4
mkdir -p runs/loop-sft-qnorm-eval/attempts
python3 -u scripts/loop_sft_qnorm_eval.py 2>&1 | tee runs/loop-sft-qnorm-eval/attempts/score-$(hostname)-$(date -u +%Y%m%dT%H%M%SZ).log
