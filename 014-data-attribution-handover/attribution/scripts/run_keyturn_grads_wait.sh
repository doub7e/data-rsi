#!/bin/bash
# Waits (at most 3 h) for runs/keyturn-probe/query-pack.json, then runs scripts/run_keyturn_grads.sh $1 $2.
# Submitted while the cluster's B300 pool was full, so the queue wait overlaps the sampling and labelling.
set -euo pipefail
root=/scratch/cvlab/home/shuli/data-rsi/012-lorif-agent-audit
for i in $(seq 1 360); do [ -f "$root/runs/keyturn-probe/query-pack.json" ] && break; sleep 30; done
test -f "$root/runs/keyturn-probe/query-pack.json"
sleep 5
exec /bin/bash "$root/scripts/run_keyturn_grads.sh" "$1" "$2"
