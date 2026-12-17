#!/bin/bash
# GPU batch job: start the evaluation vLLM server in this pod, then resample through it.  $1 = run id
set -euo pipefail
root=/scratch/cvlab/home/shuli/data-rsi/012-lorif-agent-audit
cd "$root"
mkdir -p "runs/$1/attempts"
log="runs/$1/attempts/$(hostname)-$(date -u +%Y%m%dT%H%M%SZ)"
bash scripts/serve_audit_eval.sh chatml > "$log.server.log" 2>&1 &
server=$!
trap 'kill $server 2>/dev/null || true' EXIT
for i in $(seq 1 120); do
  if python3 -c "import urllib.request;urllib.request.urlopen('http://127.0.0.1:8000/v1/models',timeout=5)" 2>/dev/null; then break; fi
  kill -0 $server 2>/dev/null || { echo "server died"; tail -50 "$log.server.log"; exit 1; }
  sleep 10
done
export AUDIT_API_BASE=http://127.0.0.1:8000/v1 RESAMPLE_CONCURRENCY="${RESAMPLE_CONCURRENCY:-128}" PYTHONPATH="$root/scripts"
python3 -u scripts/resample.py "$1" 2>&1 | tee "$log.client.log"
