#!/usr/bin/env bash
set -euo pipefail

export PATH="/opt/sft/bin:$PATH"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
code_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
root=$code_dir
while [[ ! -f "$root/experiment.json" ]]; do
    [[ "$root" != / ]] || { echo "Cannot locate experiment.json above $code_dir" >&2; exit 1; }
    root=$(dirname -- "$root")
done
run_dir="$root/runs/${1:?usage: run_keyturn_grpo.sh RUN_ID}"
mkdir -p "$run_dir/attempts"
log="$run_dir/attempts/$(hostname)-$(date -u +%Y%m%dT%H%M%SZ).log"

CUDA_VISIBLE_DEVICES="" python -u "$code_dir/test_keyturn_grpo.py" 2>&1 | tee -a "$log"
python -u "$code_dir/keyturn_grpo.py" "$run_dir/train-config.json" 2>&1 | tee -a "$log"
