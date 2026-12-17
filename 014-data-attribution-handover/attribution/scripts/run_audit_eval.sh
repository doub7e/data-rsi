#!/usr/bin/env bash
set -euo pipefail
root=/scratch/cvlab/home/shuli/data-rsi/012-lorif-agent-audit
native=/scratch/cvlab/home/shuli/data-rsi/004-runai-native-eval
export PATH="/opt/harbor/bin:$native/bin:$PATH"
export KUBECONFIG=/scratch/cvlab/home/shuli/.codex/secrets/native-runai-kubeconfig.json
export NATIVE_AUTH_GUARD=1 NATIVE_RUN_LABEL="lorif-$1" AUDIT_SERVE_POD_PREFIX="lorif-c-serve-${1#eval-coldstart-}-1206-"
export PYTHONPATH="$root/scripts:$native/native:$native/scripts"
export HARBOR_DISABLE_TELEMETRY=1 OTEL_SDK_DISABLED=true
mkdir -p "$root/runs/$1/attempts"
/opt/harbor/bin/python -u "$root/scripts/audit_eval.py" "$1" "$2" 2>&1 | tee -a "$root/runs/$1/attempts/$(hostname)-$(date -u +%Y%m%dT%H%M%SZ).log"
