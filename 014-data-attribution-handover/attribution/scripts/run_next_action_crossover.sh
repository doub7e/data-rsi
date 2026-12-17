#!/bin/bash
set -euo pipefail
cd /scratch/cvlab/home/shuli/data-rsi/012-lorif-agent-audit
export PYTHONPATH="$PWD/scripts" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2
/opt/sft/bin/python -u scripts/job_entry.py next-action-outcome-crossover next_action_crossover_gpu.py
/opt/sft/bin/python -u scripts/job_entry.py next-action-outcome-crossover next_action_crossover_report.py
