#!/bin/bash
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
cd "$root"
export BEHAVIOR_B300_RUN=async-dispatch-b300
/bin/bash scripts/run_behavior_scale_b300.sh
PYTHONPATH="$root/scripts:$root/../qwen_math_fd_reliability_20261108/runtime/pyarrow" OPENBLAS_NUM_THREADS=2 python3 scripts/async_dispatch_review.py async-dispatch-b300
