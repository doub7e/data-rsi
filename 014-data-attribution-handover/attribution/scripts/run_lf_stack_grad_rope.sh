#!/bin/bash
# H200 job (data-rsi-sft image, the one-step runs' own stack): batch gradient on LLaMA-Factory's model stack without
# DeepSpeed vs the sgd_adam_step arithmetic (scripts/lf_stack_grad_rope.py: RoPE inv_freq in bf16).  $1 = comma-separated arms.
set -euo pipefail
root=/scratch/cvlab/home/shuli/data-rsi/012-lorif-agent-audit
cd "$root"
export PATH=/opt/sft/bin:$PATH PYTHONPATH="$root/scripts"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 HF_HOME=/tmp/hf
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p runs/sgd-adam-step/attempts
log="runs/sgd-adam-step/attempts/lfrope-$(hostname)-$(date -u +%Y%m%dT%H%M%SZ).log"
echo "LFROPE arms=$1 $(date -u)" | tee -a "$log"
nvidia-smi -L | tee -a "$log"
python3 -u scripts/lf_stack_grad_rope.py "$1" 2>&1 | tee -a "$log"
