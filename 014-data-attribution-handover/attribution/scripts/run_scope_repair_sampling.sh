#!/bin/bash
set -euo pipefail
cd "$(cd "$(dirname "$0")/.." && pwd)"
stage=scope-repair-native-sampling
entry=sample
if [ "${1:-}" = extra ]; then
  stage=scope-repair-native-sampling-extra
  entry=sample-extra
fi
mkdir -p "runs/$stage/attempts"
log="runs/$stage/attempts/$(hostname).log"
export PYTHONPATH="$PWD/scripts"
bash scripts/serve_tbv2_audit.sh 1536 > "$log.server.log" 2>&1 &
server=$!
trap 'kill -TERM "$server" 2>/dev/null || true' EXIT
python3 -u scripts/job_entry.py "$stage" scope_repair_native.py "$entry" 2>&1 | tee -a "$log"

