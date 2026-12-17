#!/bin/bash
# Continued SFT for one condition (data-rsi-sft image).  $1 = condition.  Global batch 16 on any GPU count.
set -euo pipefail
root=/scratch/cvlab/home/shuli/data-rsi/012-lorif-agent-audit
cd "$root"
c="$1"
run="${LOOP_SFT_RUN:-loop-sft}"
export PATH=/opt/sft/bin:$PATH
ngpu=$(nvidia-smi -L | wc -l)
ga=$((16 / ngpu))
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=disabled TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True FORCE_TORCHRUN=1 NPROC_PER_NODE=$ngpu
export HF_HOME=/tmp/hf HF_DATASETS_CACHE=/tmp/hf-datasets TORCH_EXTENSIONS_DIR=/tmp/torch-ext
mkdir -p runs/$run/attempts
out=runs/$run/ckpt/$c
if [ -f "$out/model.safetensors.index.json" ] && [ -f "$out/train_results.json" ]; then echo "SKIP $c (complete)"; exit 0; fi
rm -rf "$out"
log=runs/$run/attempts/$(hostname)-$c-$(date -u +%Y%m%dT%H%M%SZ).log
echo "TRAIN $run/$c gpus=$ngpu ga=$ga $(date -u)" | tee "$log"
llamafactory-cli train configs/$run/$c.yaml gradient_accumulation_steps=$ga >> "$log" 2>&1
test -f "$out/model.safetensors.index.json"
python3 - "$out" "$c" "$run" << 'PY'
import json, sys, datetime
out, c, run = sys.argv[1], sys.argv[2], sys.argv[3]
r = json.load(open(f'{out}/train_results.json'))
st = json.load(open(f'{out}/trainer_state.json'))
json.dump({'condition': c, 'at': datetime.datetime.now(datetime.timezone.utc).isoformat(), 'train_results': r,
           'global_step': st['global_step'], 'log_history': st['log_history']},
          open(f'runs/{run}/train-{c}.json', 'w'), indent=1)
PY
echo "DONE $c $(date -u)" | tee -a "$log"
