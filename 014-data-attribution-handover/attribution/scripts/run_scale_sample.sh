#!/bin/bash
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
cd "$root"
stage=behavior-scale-sampling
log="runs/$stage/attempts/$(hostname)-$(date -u +%Y%m%dT%H%M%SZ).log"
bash scripts/serve_tbv2_audit.sh 4096 >"runs/$stage/attempts/$(hostname).server.log" 2>&1 &
server=$!
trap 'kill -TERM "$server" 2>/dev/null || true' EXIT
python3 -u scripts/job_entry.py "$stage" behavior_scale_sample.py 2>&1 | tee -a "$log"
