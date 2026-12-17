#!/bin/bash
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
cd "$root"
stage=same-prefix-pip-sampling-extra
mkdir -p "runs/$stage/attempts"
log="runs/$stage/attempts/$(hostname)"
bash scripts/serve_tbv2_audit.sh 4096 >"$log.server.log" 2>&1 &
server=$!
trap 'kill -TERM "$server" 2>/dev/null || true' EXIT
python3 -u scripts/job_entry.py "$stage" same_prefix_pip_more.py sample 2>&1 | tee "$log.log"
