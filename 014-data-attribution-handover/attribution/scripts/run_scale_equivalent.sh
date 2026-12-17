#!/bin/bash
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"; cd "$root"
export PYTHONPATH="$root/assets/lorif/src:$root/scripts"
export TBV2_AUDIT_CONFIG=configs/behavior-scale-equivalent.json
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=3
stage=behavior-scale-equivalent-attribution
log="runs/$stage/attempts/$(hostname)-$(date -u +%Y%m%dT%H%M%SZ).log"
exec > >(tee -a "$log") 2>&1
/opt/sft/bin/python -u scripts/behavior_scale_equivalent_python.py
/opt/sft/bin/python -u scripts/job_entry.py "$stage" behavior_scale_h200.py
/opt/sft/bin/python -u scripts/behavior_scale_stability.py
/opt/sft/bin/python -u scripts/behavior_scale_rank_review.py --score-run "$stage" --output-run behavior-scale-equivalent-retrieval
