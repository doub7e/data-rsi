#!/usr/bin/env bash
# RunAI entry (data-rsi-sft image, CPU): merge the epoch-1 adapter of keyturn-trajgrpo (control arm traj-ep1 of keyturn-offline-fix) (merge code validated on A's
# epoch 3 against out/merged on 2026-12-10, runs/keyturn-scratch-eval/attempts/merge-epoch1-*.log).
set -euo pipefail
cd /scratch/cvlab/home/shuli/data-rsi/012-lorif-agent-audit
export PATH="/opt/sft/bin:$PATH" PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=16
log=runs/keyturn-trajgrpo/attempts/merge-epoch1-$(hostname).log; mkdir -p "$(dirname "$log")"
[ -d runs/keyturn-trajgrpo/out/merged-epoch1 ] || python -u scripts/merge_epoch_adapter.py merge keyturn-trajgrpo 1 2>&1 | tee -a "$log"
echo MERGE_ALL_DONE | tee -a "$log"
