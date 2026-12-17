#!/bin/bash
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
cd "$root"
stage=think-repeat-heldout-sampling
mkdir -p "runs/$stage/attempts"
export BEHAVIOR_SAMPLING_RUN="$stage"
export BEHAVIOR_SAMPLING_PLAN="runs/$stage/replay-plan.json"
export BEHAVIOR_SAMPLING_CONFIG=configs/behavior-native-parser.json
log="runs/$stage/attempts/$(hostname)"
bash scripts/serve_tbv2_audit.sh 4096 >"$log.server.log" 2>&1 &
server=$!
trap 'kill -TERM "$server" 2>/dev/null || true' EXIT
python3 -u scripts/job_entry.py "$stage" repeat_think_heldout.py compute 2>&1 | tee "$log.log"
