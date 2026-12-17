#!/bin/bash
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
cd "$root"
export PYTHONPATH="$root/assets/lorif/src:$root/scripts"
export TBV2_AUDIT_CONFIG="${1:-configs/behavior-scale.json}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
stage="$(/opt/sft/bin/python -c 'from common import ROOT,get; import os; print(get(ROOT/os.environ["TBV2_AUDIT_CONFIG"])["run_prefix"]+"-attribution")')"
log="runs/$stage/attempts/$(hostname)-$(date -u +%Y%m%dT%H%M%SZ).log"
/opt/sft/bin/python -u scripts/job_entry.py "$stage" behavior_scale_h200.py 2>&1 | tee -a "$log"
/opt/sft/bin/python -u scripts/behavior_scale_stability.py 2>&1 | tee -a "$log"
if [ "$stage" = behavior-scale-format-attribution ]; then
    /opt/sft/bin/python -u scripts/behavior_scale_rank_review.py --score-run "$stage" 2>&1 | tee -a "$log"
fi
