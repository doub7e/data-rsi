#!/bin/bash
set -euo pipefail
cd /scratch/cvlab/home/shuli/data-rsi/012-lorif-agent-audit
stage=scope-repair-native-attribution
export PYTHONPATH="$PWD/assets/lorif/src:$PWD/scripts"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
/opt/sft/bin/python -u scripts/job_entry.py "$stage" scope_repair_h200.py

