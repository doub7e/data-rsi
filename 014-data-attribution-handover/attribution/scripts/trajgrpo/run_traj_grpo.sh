#!/usr/bin/env bash
set -euo pipefail

run_id=${1:?usage: run_traj_grpo.sh RUN_ID NPROC}
nproc=${2:?usage: run_traj_grpo.sh RUN_ID NPROC}
[[ "$nproc" =~ ^[1-8]$ ]] || { echo "NPROC must be 1 through 8" >&2; exit 2; }
export PATH="/opt/sft/bin:$PATH"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
code_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
root=$code_dir
while [[ ! -f "$root/experiment.json" ]]; do
    [[ "$root" != / ]] || { echo "Cannot locate experiment.json above $code_dir" >&2; exit 1; }
    root=$(dirname -- "$root")
done
run_dir="$root/runs/$run_id"
mkdir -p "$run_dir/attempts"
log="$run_dir/attempts/$(hostname)-$(date -u +%Y%m%dT%H%M%SZ).log"

CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 python -u "$code_dir/test_traj_grpo.py" 2>&1 | tee -a "$log"
torchrun --standalone --nproc_per_node="$nproc" "$code_dir/traj_grpo.py" "$run_dir/train-config.json" 2>&1 | tee -a "$log"
