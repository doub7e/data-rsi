#!/bin/bash
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
cd "$root"
stage=same-prefix-think-newline-intervention
mkdir -p "runs/$stage/attempts"
export PYTHONPATH="$root/scripts"
log="runs/$stage/attempts/$(hostname)"
bash scripts/serve_tbv2_audit.sh 4096 >"$log.server.log" 2>&1 &
server=$!
trap 'kill -TERM "$server" 2>/dev/null || true' EXIT
python3 -u scripts/job_entry.py "$stage" same_prefix_think_newline.py compute 2>&1 | tee "$log.log"
