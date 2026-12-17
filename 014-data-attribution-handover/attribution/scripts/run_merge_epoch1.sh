#!/usr/bin/env bash
# RunAI entry (data-rsi-sft image, CPU): validate the per-epoch merge on A's last epoch, then merge epoch-1 adapters of A and B.
set -euo pipefail
cd /scratch/cvlab/home/shuli/data-rsi/012-lorif-agent-audit
export PATH="/opt/sft/bin:$PATH" PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=16
log=runs/keyturn-scratch-eval/attempts/merge-epoch1-$(hostname).log; mkdir -p "$(dirname "$log")"
python -u scripts/merge_epoch_adapter.py check keyturn-grpo-a 3 2>&1 | tee -a "$log"
for run in keyturn-grpo-a keyturn-grpo-b; do
  [ -d runs/$run/out/merged-epoch1 ] || python -u scripts/merge_epoch_adapter.py merge $run 1 2>&1 | tee -a "$log"
done
echo MERGE_ALL_DONE | tee -a "$log"
