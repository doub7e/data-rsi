#!/bin/bash
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
cd "$root"
export PATH="$root/../004-runai-native-eval/bin:$PATH"
stage=tbv2-async-rejudge
log="runs/$stage/attempts/$(hostname)-$(date -u +%Y%m%dT%H%M%SZ).log"
/opt/harbor/bin/python -u scripts/job_entry.py "$stage" tbv2_async_rejudge.py 2>&1 | tee -a "$log"
