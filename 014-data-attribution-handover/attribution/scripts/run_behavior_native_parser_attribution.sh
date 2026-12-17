#!/bin/bash
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
cd "$root"
stage=behavior-native-parser-attribution
export PYTHONPATH="$root/assets/lorif/src:$root/scripts" TBV2_AUDIT_CONFIG=configs/behavior-native-parser.json
export BEHAVIOR_REPLAY_SAMPLING_RUN=behavior-native-parser-sampling
export BEHAVIOR_REPLAY_ATTRIBUTION_RUN="$stage"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=3
log="runs/$stage/attempts/$(hostname).log"
exec > >(tee -a "$log") 2>&1
if [ ! -f "runs/$stage/baseline-result.json" ]; then
 /opt/sft/bin/python -u scripts/job_entry.py "$stage" behavior_native_parser_baseline.py
fi
if [ ! -f "runs/$stage/audit-score-check.json" ]; then
 /opt/sft/bin/python -u scripts/job_entry.py "$stage" behavior_native_side_scores.py
fi
