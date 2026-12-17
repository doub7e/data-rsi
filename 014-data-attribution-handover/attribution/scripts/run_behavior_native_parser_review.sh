#!/bin/bash
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
cd "$root"
stage=behavior-native-parser-attribution
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=2
log="runs/$stage/attempts/$(hostname).log"
exec > >(tee -a "$log") 2>&1
/opt/sft/bin/python -u scripts/job_entry.py "$stage" behavior_native_export_evidence.py
/opt/sft/bin/python -u scripts/behavior_native_audit_page.py "runs/$stage/audit-evidence.json"
/opt/sft/bin/python -u scripts/job_entry.py "$stage" behavior_native_finalize_review.py
