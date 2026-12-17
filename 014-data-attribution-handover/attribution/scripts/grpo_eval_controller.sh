#!/bin/bash
# Local controller (jump host, polling only) for one arm of keyturn-grpo-eval:
#   $1 = arm: base-train | a | b
# a/b: wait for runs/keyturn-grpo-<arm>/out (state succeeded, merged/config.json) -> resample on B300 with MODEL_DIR
# -> bonplan -> CPU worker (interactive) -> serve on B300 once the worker runs -> wait -> one same-seed fill pass
# -> delete jobs. base-train: same, from the base model (samples may already be requested by hand).
# Every submission and outcome is appended to runs/keyturn-grpo-eval/run.json attempts. Stops on any failed job.
set -uo pipefail
arm=$1
root=/mnt/cvlab/scratch/cvlab/home/shuli/data-rsi/012-lorif-agent-audit
croot=/scratch/cvlab/home/shuli/data-rsi/012-lorif-agent-audit
cd "$root"
export KUBECONFIG=/mnt/cvlab/scratch/cvlab/home/shuli/.codex/secrets/native-runai-kubeconfig.json
VLLM=vllm/vllm-openai@sha256:6ee133356d49ed24cee03dd0cda3d3980279a11c107ce3e752c89e76540f41c9
WORKER=$(python3 -c "import json;print(json.load(open('configs/audit-eval.json'))['worker_image'])")
tag=${arm/base-train/bt}
RS=lorif-c-ge-$tag-rs-1209; SV=lorif-c-ge-$tag-serve-1209; WK=lorif-c-ge-$tag-bon-1209; FL=lorif-c-ge-$tag-fill-1209
[ "$arm" = base-train ] && RS=lorif-c-grpo-eval-rs-btrain-1209
model_env=(); [ "$arm" != base-train ] && model_env=(--environment MODEL_DIR=runs/keyturn-grpo-$arm/out/merged)
E=runs/keyturn-grpo-eval
log() { echo "$(date -u +%FT%TZ) [$arm] $*"; }
record() {  # record <job> <status|-> <note>
  python3 - "$1" "$2" "$3" <<'EOF'
import json, os, sys, datetime
job, status, note = sys.argv[1:4]
now = datetime.datetime.now(datetime.timezone.utc).isoformat()
p = 'runs/keyturn-grpo-eval/run.json'; d = json.load(open(p))
hit = [a for a in d['attempts'] if a['job'] == job and a.get('status') in (None, 'running')]
if status == '-':
    d['attempts'].append({'job': job, 'submitted_at': now, 'stage': note})
else:
    if hit:
        for a in hit:
            a.update(status=status, finished_at=now, note=note)
    else:
        d['attempts'].append({'job': job, 'status': status, 'finished_at': now, 'note': note})
json.dump(d, open(p + '.tmp', 'w'), ensure_ascii=False, indent=1); os.replace(p + '.tmp', p)
EOF
}
jstatus() { runai list 2>/dev/null | awk -v j="$1" '$1==j {print $2}'; }
gone() { runai delete job "$1" -p cvlab-shuli >/dev/null 2>&1; for _ in $(seq 60); do s=$(jstatus "$1"); [ -z "$s" ] || [ "$s" = Deleted ] && return 0; sleep 5; done; }
wait_job_terminal() {  # returns 0 on Succeeded, 1 on Failed/missing
  while true; do
    s=$(jstatus "$1")
    case "$s" in Succeeded) return 0;; Failed|Error|"") log "job $1 status '$s'"; return 1;; esac
    sleep 60
  done
}
submit_worker() {  # submit_worker <job> <stage>
  runai submit -p cvlab-shuli --name "$1" --interactive --image "$WORKER" --image-pull-policy IfNotPresent --gpu 0 \
    --cpu 8 --memory 24G --backoff-limit 0 --existing-pvc claimname=cvlab-scratch,path=/scratch --run-as-uid 223974 \
    --run-as-gid 11166 --environment USER=shuli --environment LOGNAME=shuli --environment SERVE_PREFIX=$SV- \
    --command -- /bin/bash $croot/scripts/run_keyturn_bon_worker.sh keyturn-grpo-eval/$arm-bon run >/dev/null 2>&1 \
    && record "$1" - "$2" && log "submitted $1"
}

# 1. trained model
if [ "$arm" != base-train ]; then
  until python3 -c "import json,sys;sys.exit(0 if json.load(open('runs/keyturn-grpo-$arm/out/state.json'))['state']=='succeeded' else 1)" 2>/dev/null \
        && [ -f runs/keyturn-grpo-$arm/out/merged/config.json ]; do sleep 120; done
  log "training succeeded; merged model present"
fi
# 2. resample
if [ ! -f $E/$arm-samples/engine.json ] && [ -z "$(jstatus $RS)" ]; then
  runai submit -p cvlab-shuli --name $RS --image $VLLM --node-pools b300 --gpu 1 --cpu 8 --memory 128G --large-shm \
    --backoff-limit 0 --run-as-uid 223974 --run-as-gid 11166 --environment USER=shuli --environment LOGNAME=shuli \
    "${model_env[@]}" --existing-pvc claimname=cvlab-scratch,path=/scratch \
    --command -- /bin/bash $croot/scripts/run_resample_offline.sh keyturn-grpo-eval/$arm-samples >/dev/null 2>&1 \
    && record $RS - "resample $arm（B300${model_env:+，MODEL_DIR=runs/keyturn-grpo-$arm/out/merged}）" && log "submitted $RS"
fi
until python3 -c "import json,sys;sys.exit(0 if json.load(open('$E/$arm-samples/state.json'))['stage']=='generated' else 1)" 2>/dev/null; do
  s=$(jstatus $RS); case "$s" in Failed|Error) log "resample job failed"; record $RS failed "resample failed"; exit 1;; esac
  sleep 60
done
n=$(ls $E/$arm-samples/samples/*/s*.json | wc -l); log "resample done: $n samples"
record $RS succeeded "$n samples generated; job deleted"; gone $RS
# 3. plan
[ -f $E/$arm-bon/plan.json ] || python3 scripts/keyturn_grpo_eval.py bonplan $arm || { log "bonplan failed"; exit 1; }
# 4./5. worker, then serve once the worker runs
run_pass() {  # run_pass <worker job> <stage note>
  submit_worker "$1" "$2"
  local miss=0
  while true; do
    case "$(jstatus "$1")" in
      Running|Succeeded) break;;
      Failed|Error) log "worker $1 failed to start"; record "$1" failed "worker failed to start"; return 1;;
      "") miss=$((miss+1)); [ $miss -gt 20 ] && { log "worker $1 not listed"; return 1; };;
    esac
    sleep 30
  done
  if [ -z "$(jstatus $SV)" ]; then
    runai submit -p cvlab-shuli --name $SV --image $VLLM --image-pull-policy IfNotPresent --gpu 1 --cpu 8 --memory 48G \
      --backoff-limit 0 --existing-pvc claimname=cvlab-scratch,path=/scratch --run-as-uid 223974 --run-as-gid 11166 \
      --environment USER=shuli --environment LOGNAME=shuli --environment MAX_NUM_SEQS=64 "${model_env[@]}" \
      --node-pools b300 --large-shm --command -- /bin/bash $croot/scripts/serve_audit_eval.sh chatml >/dev/null 2>&1 \
      && record $SV - "vLLM serve $arm（chatml, MAX_NUM_SEQS=64, B300${model_env:+, MODEL_DIR=runs/keyturn-grpo-$arm/out/merged}）" && log "submitted $SV"
  fi
  until python3 -c "import json,sys;sys.exit(0 if json.load(open('$E/$arm-bon/state.json'))['state']=='succeeded' else 1)" 2>/dev/null \
        && [ "$(jstatus "$1")" != Running ]; do
    case "$(jstatus "$1")" in Failed|Error) log "worker $1 failed"; record "$1" failed "worker failed"; return 1;; esac
    case "$(jstatus $SV)" in Failed|Error) log "serve failed"; record $SV failed "serve failed"; return 1;; esac
    sleep 60
  done
  m=$(python3 -c "import json;print(json.load(open('$E/$arm-bon/result.json'))['metrics'])")
  record "$1" succeeded "done: $m; job deleted"; gone "$1"; log "pass done: $m"
}
run_pass $WK "continuations $arm（并发 32）" || exit 1
# 6. one same-seed fill pass for null rewards
cp $E/$arm-bon/result.json $E/$arm-bon/result-before-fill1.json
python3 -c "import json;json.dump({'state':'planned','stage':'fill1'},open('$E/$arm-bon/state.json','w'))"
out=$(python3 scripts/keyturn_bon_fill.py keyturn-grpo-eval/$arm-bon); log "$out"
if ! echo "$out" | grep -q "ARCHIVED 0 "; then
  run_pass $FL "fill 1：null 同 seed 重跑（归档于 $arm-bon/recovery/）" || exit 1
fi
record $SV succeeded "serve 删除（$arm 续跑与 fill 完成）"; gone $SV
log "ARM_DONE"
