#!/bin/bash
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
cd "$root"
export PYTHONPATH="$root/scripts"
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2
export TBV2_AUDIT_CONFIG=configs/behavior-scale.json
stage=behavior-scale-retrieval
log="runs/$stage/attempts/$(hostname)-$(date -u +%Y%m%dT%H%M%SZ).log"
exec > >(tee -a "$log") 2>&1
/opt/sft/bin/python -u scripts/behavior_scale_stability.py
/opt/sft/bin/python -u scripts/job_entry.py "$stage" behavior_scale_rank_review.py --score-run behavior-scale-format-attribution
