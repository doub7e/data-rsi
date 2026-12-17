"""One-step causal test of the close-hazard LoRIF ranking (runs/loop-hzstep; criteria in runs/loop-hzstep-eval/run.json).

    loop_hzstep.py plan     (CPU)  -> runs/loop-hzstep/plan.json
    LOOP_SFT_RUN=loop-hzstep scripts/run_loop_sft_data.sh    (CPU job)  -> data/<cond>/train.jsonl, configs
    scripts/run_loop_hzstep.sh <cond>   (H200 x2)  -> runs/loop-hzstep/ckpt/<cond>

Why: runs/loop-hazard-attr-32k met its pre-registered local test (DECISION H1: arm predictions order the 5 one-step
arms by -dHq4 and by held-out loop rate, rho 0.90 / 0.80, incl. the reasoning-length effect the old query missed).
H1 asks for a direct causal test of its ranking.  Its top and bottom rows are both long-reasoning rows, so the test
is against a reasoning-matched control.
Conditions (128 rows each, recipe identical to runs/loop-onestep: one fresh AdamW step, lr 2e-5, the 128 rows as one
global batch, train seed 42):
  hz_top   the 128 rows with the largest loop-promoting hazard score c (runs/loop-hazard-attr-32k/contrast-hazard-exact.npy)
  hz_bot   the 128 rows with the most negative c (loop-suppressing)
  hz_ctrl  matched draw for hz_top (scripts/loop_onestep2.py::matcher, match seed 7; pool excludes hz_top and hz_bot)
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, get, now, put, run_path, sha  # noqa: E402
from loop_onestep2 import matcher  # noqa: E402
from loop_sft import BALANCED, row_covariates  # noqa: E402

RUN = 'loop-hzstep'
SOURCE = 'runs/loop-hazard-attr-32k/contrast-hazard-exact.npy'
K = 128


def plan():
    d = run_path(RUN)
    d.mkdir(exist_ok=True)
    f = d / 'plan.json'
    assert not f.exists(), 'plan is frozen'
    c = np.load(ROOT / SOURCE)
    order = np.argsort(-c, kind='stable')
    top, bot = order[:K], order[-K:]
    cov, patched = row_covariates()
    pool = np.ones(len(c), bool)
    pool[top] = False
    pool[bot] = False
    match, bal = matcher(top, cov)
    ctrl = match(pool, 7)
    conds = {'hz_top': top, 'hz_ctrl': ctrl, 'hz_bot': bot}
    labels = get(run_path('loop-train-labels-32k') / 'rows.json')
    loopy = np.zeros(len(c), bool)
    loopy[labels['loop']['row_ids']] = True
    old = np.load(run_path('loop-attr-32k') / 'contrast-b300-loop-qnorm-full.npy')
    q = get(run_path('loop-sft-qnorm') / 'plan.json')['conditions']['top']

    def describe(v):
        return {'hazard_contrast_mean': float(c[v].mean()), 'old_qnorm_contrast_sum': float(old[v].sum()),
                **{f'{b}_mean': float(cov[b][v].mean()) for b in BALANCED},
                'loop_rows': int(loopy[v].sum()), 'truncated_rows': int(patched[v].sum()),
                'overlap_old_qnorm_top128': len(set(map(int, v)) & set(q))}
    put(f, {'at': now(), 'definition': __doc__, 'source': SOURCE, 'source_sha256': sha(ROOT / SOURCE), 'K': K,
            'conditions': {k: [int(x) for x in v] for k, v in conds.items()}, 'seeds': {k: 42 for k in conds},
            'balance_smd': {'hz_ctrl_vs_hz_top': bal(ctrl), 'hz_bot_vs_hz_top': bal(bot)},
            'describe': {k: describe(v) for k, v in conds.items()},
            'recipe': 'identical to runs/loop-onestep (one AdamW step, lr 2e-5, 128 rows as one global batch)'})
    print(json.dumps({k: describe(v) for k, v in conds.items()}, indent=0))
    print(json.dumps({'hz_ctrl': bal(ctrl), 'hz_bot': bal(bot)}))


if __name__ == '__main__':
    {'plan': plan}[sys.argv[1]](*sys.argv[2:])
