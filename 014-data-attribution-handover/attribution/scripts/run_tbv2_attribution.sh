#!/bin/bash
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
cd "$root"
export PYTHONPATH="$root/assets/lorif/src:$root/scripts"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export TBV2_AUDIT_CONFIG="${1:-configs/tbv2-turn-audit.json}"
prefix="$(/opt/sft/bin/python -c 'import json,os; print(json.load(open(os.environ["TBV2_AUDIT_CONFIG"])).get("run_prefix","tbv2-turn"))')"
stage="$prefix-attribution"
log="runs/$stage/attempts/$(hostname)-$(date -u +%Y%m%dT%H%M%SZ).log"
/opt/sft/bin/python -u scripts/job_entry.py "$stage" tbv2_attribution.py 2>&1 | tee -a "$log"
