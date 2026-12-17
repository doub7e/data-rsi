#!/bin/bash
# CPU job (data-rsi-sft image): LLaMA-Factory's collator padding rule (scripts/lf_padding_source.py).
set -euo pipefail
root=/scratch/cvlab/home/shuli/data-rsi/012-lorif-agent-audit
cd "$root"
export PATH=/opt/sft/bin:$PATH PYTHONPATH="$root/scripts" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=1 HF_HOME=/tmp/hf
log=runs/sgd-adam-step/attempts/lf-padding-$(hostname)-$(date -u +%Y%m%dT%H%M%SZ).log
python3 -u scripts/lf_padding_source.py 2>&1 | tee "$log"
