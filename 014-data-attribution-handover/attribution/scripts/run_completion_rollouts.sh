#!/bin/bash
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
native="$root/../004-runai-native-eval"
export PATH="/opt/harbor/bin:$native/bin:$PATH"
export KUBECONFIG=/scratch/cvlab/home/shuli/.codex/secrets/native-runai-kubeconfig.json
export PYTHONPATH="$root/scripts:$root/../008-openthoughts-easier-probes/scripts:$native/native"
export NATIVE_AUTH_GUARD=1 NATIVE_RUN_LABEL=lorif-tbv2-completion HARBOR_DISABLE_TELEMETRY=1 OTEL_SDK_DISABLED=true
cd "$root"
stage=tbv2-completion-rollouts
log="runs/$stage/attempts/$(hostname)-$(date -u +%Y%m%dT%H%M%SZ).log"
/opt/harbor/bin/python -u scripts/job_entry.py "$stage" completion_rollouts.py "$1" 2>&1 | tee -a "$log"
