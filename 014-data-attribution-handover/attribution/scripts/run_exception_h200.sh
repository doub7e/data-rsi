#!/bin/bash
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
cd "$root"
bash scripts/run_behavior_scale_h200.sh configs/behavior-scale-exception.json
export PYTHONPATH="$root/assets/lorif/src:$root/scripts"
stage=behavior-scale-exception-retrieval
mkdir -p "runs/$stage/attempts"
/opt/sft/bin/python -u scripts/behavior_scale_exception_retrieval.py --score-run behavior-scale-exception-attribution 2>&1 | tee "runs/$stage/attempts/$(hostname)-review.log"
