#!/usr/bin/env bash
# RunAI CPU worker for scripts/scratch_eval_extra3.py: $1 = arm (tfix | rft | traj-ep1). The serve pod is found by $SERVE_PREFIX.
set -euo pipefail
root=/scratch/cvlab/home/shuli/data-rsi/012-lorif-agent-audit
native=/scratch/cvlab/home/shuli/data-rsi/004-runai-native-eval
export PATH="/opt/harbor/bin:$native/bin:$PATH"
export KUBECONFIG=/scratch/cvlab/home/shuli/.codex/secrets/native-runai-kubeconfig.json
export NATIVE_AUTH_GUARD=1 NATIVE_RUN_LABEL="lorif-scratch-$1" AUDIT_SERVE_POD_PREFIX="$SERVE_PREFIX"
export PYTHONPATH="$root/scripts:$native/native:$native/scripts"
export HARBOR_DISABLE_TELEMETRY=1 OTEL_SDK_DISABLED=true
mkdir -p "$root/runs/keyturn-scratch-eval-$1/attempts"
echo "SCRATCH_EVAL arm=$1 serve_prefix=$SERVE_PREFIX host=$(hostname)"
/opt/harbor/bin/python -u "$root/scripts/scratch_eval_extra3.py" run "$1" 2>&1 | tee -a "$root/runs/keyturn-scratch-eval-$1/attempts/$(hostname)-$(date -u +%Y%m%dT%H%M%SZ).log"
