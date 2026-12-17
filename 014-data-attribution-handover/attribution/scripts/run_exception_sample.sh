#!/bin/bash
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
cd "$root"
export BEHAVIOR_SAMPLING_RUN=behavior-scale-exception-sampling BEHAVIOR_SAMPLING_CONFIG=configs/behavior-scale-exception-sampling.json BEHAVIOR_SAMPLING_PLAN=runs/behavior-scale-tool/exception-replay-plan.json
d="runs/$BEHAVIOR_SAMPLING_RUN/attempts"
bash scripts/serve_tbv2_audit.sh 4096 >"$d/$(hostname).server.log" 2>&1 &
server=$!
trap 'kill -TERM "$server" 2>/dev/null || true' EXIT
python3 -u scripts/job_entry.py "$BEHAVIOR_SAMPLING_RUN" behavior_scale_sample.py 2>&1 | tee -a "$d/$(hostname)-$(date -u +%Y%m%dT%H%M%SZ).log"
