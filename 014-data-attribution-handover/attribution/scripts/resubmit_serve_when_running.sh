#!/usr/bin/env bash
# Resubmit a (deleted) base-model or trained-model vLLM serve on B300 once the CPU worker that needs it is Running,
# so the GPU never idles while the worker waits for a CPU node. $1 = worker job, $2 = serve job, $3 = MODEL_DIR or "".
set -uo pipefail
export KUBECONFIG=/mnt/cvlab/scratch/cvlab/home/shuli/.codex/secrets/native-runai-kubeconfig.json
w=$1; s=$2; md=${3:-}
st() { runai list 2>/dev/null | awk -v j="$1" '$1==j{print $2}'; }
while :; do
  x=$(st "$w")
  [ "$x" = Running ] && break
  case "$x" in Succeeded|Failed|Deleted|"") echo "$(date -u +%FT%TZ) worker $w is '$x'; not resubmitting"; exit 1;; esac
  sleep 60
done
env_md=(); [ -n "$md" ] && env_md=(--environment "MODEL_DIR=$md")
runai submit -p cvlab-shuli --name "$s" --image vllm/vllm-openai@sha256:6ee133356d49ed24cee03dd0cda3d3980279a11c107ce3e752c89e76540f41c9 \
  --image-pull-policy IfNotPresent --gpu 1 --cpu 8 --memory 48G --backoff-limit 0 \
  --existing-pvc claimname=cvlab-scratch,path=/scratch --run-as-uid 223974 --run-as-gid 11166 \
  --environment USER=shuli --environment LOGNAME=shuli --environment MAX_NUM_SEQS=64 "${env_md[@]}" \
  --node-pools b300 --large-shm --command -- /bin/bash /scratch/cvlab/home/shuli/data-rsi/012-lorif-agent-audit/scripts/serve_audit_eval.sh chatml \
  >/dev/null 2>&1 && echo "$(date -u +%FT%TZ) worker $w Running; resubmitted $s" || echo "$(date -u +%FT%TZ) resubmit of $s FAILED"
