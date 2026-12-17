#!/bin/bash
set -euo pipefail
cd /scratch/cvlab/home/shuli/data-rsi/012-lorif-agent-audit
export PYTHONPATH="$PWD/assets/lorif/src:$PWD/scripts" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=4
/opt/sft/bin/python -u scripts/job_entry.py sft-gradient-target-balance sft_gradient_balance_gpu.py
