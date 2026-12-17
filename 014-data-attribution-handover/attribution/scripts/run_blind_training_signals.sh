#!/bin/bash
set -u
cd /scratch/cvlab/home/shuli/data-rsi/012-lorif-agent-audit
export PYTHONPATH="$PWD/assets/lorif/src:$PWD/scripts" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2
/opt/sft/bin/python -u scripts/job_entry.py next-action-deliberation next_action_deliberation_gpu.py
delib_rc=$?
/opt/sft/bin/python -u scripts/job_entry.py sft-gradient-target-balance sft_gradient_balance_gpu.py
grad_rc=$?
if [ "$grad_rc" -ne 0 ]; then exit "$grad_rc"; fi
exit "$delib_rc"
