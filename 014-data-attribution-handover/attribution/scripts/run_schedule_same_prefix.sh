#!/bin/bash
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
cd "$root"
export BEHAVIOR_SAMPLING_RUN="${1:-schedule-same-prefix-sampling}"
export BEHAVIOR_SAMPLING_PLAN=runs/$BEHAVIOR_SAMPLING_RUN/replay-plan.json
export BEHAVIOR_SAMPLING_CONFIG=runs/$BEHAVIOR_SAMPLING_RUN/sampling-config.json
stage="$BEHAVIOR_SAMPLING_RUN"
log="runs/$stage/attempts/$(hostname)"
bash scripts/serve_tbv2_audit.sh 4096 >"$log.server.log" 2>&1 &
server=$!
trap 'kill -TERM "$server" 2>/dev/null || true' EXIT
python3 -u scripts/job_entry.py "$stage" schedule_same_prefix.py sample 2>&1 | tee "$log.log"
