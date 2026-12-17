#!/bin/bash
# CPU job (data-rsi-sft image): sample order of the one-step LLaMA-Factory runs and the DeepSpeed / Trainer source
# behind their gradient numerics (scripts/lf_order_check.py).
set -euo pipefail
root=/scratch/cvlab/home/shuli/data-rsi/012-lorif-agent-audit
cd "$root"
export PATH=/opt/sft/bin:$PATH PYTHONPATH="$root/scripts"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1 HF_HOME=/tmp/hf
mkdir -p runs/sgd-adam-step/attempts runs/sgd-adam-step/v2-diag
log=runs/sgd-adam-step/attempts/lf-order-$(hostname)-$(date -u +%Y%m%dT%H%M%SZ).log
python3 -u scripts/lf_order_check.py 2>&1 | tee "$log"
