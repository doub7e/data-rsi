#!/bin/bash
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
cd "$root"
stage="$1"
log="runs/$stage/attempts/$(hostname)-$(date -u +%Y%m%dT%H%M%SZ).log"
/opt/harbor/bin/python -u scripts/job_entry.py "$stage" completion_probes.py "$@" 2>&1 | tee -a "$log"
