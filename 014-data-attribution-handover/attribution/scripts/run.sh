#!/bin/bash
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
stage="$1"
shift
cd "$root"
export HF_HUB_DISABLE_TELEMETRY=1 HF_HUB_DISABLE_IMPLICIT_TOKEN=1
export PYTHONPATH="$root/assets/lorif/src:$root/scripts"
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
mkdir -p "runs/$stage/attempts"
log="runs/$stage/attempts/${HOSTNAME:-job}-$(date -u +%Y%m%dT%H%M%SZ).log"
case "$stage" in
  assets) program=fetch_assets.py ;;
  prepare) program=prepare_turns.py ;;
  shared-forward-pilot*) program=shared_forward_pilot.py; set -- "$stage" "$@" ;;
  pilot|index-*) program=collect.py; set -- "$stage" "$@" ;;
  *) exit 2 ;;
esac
/opt/sft/bin/python -u scripts/job_entry.py "$stage" "$program" "$@" 2>&1 | tee -a "$log"
