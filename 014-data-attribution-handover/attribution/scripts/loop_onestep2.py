"""Second one-step test of the runaway-loop attribution (runs/loop-onestep2): more matched controls and a rank-band dose.

    loop_onestep2.py plan     (CPU)  -> runs/loop-onestep2/plan.json
    LOOP_SFT_RUN=loop-onestep2 scripts/run_loop_sft_data.sh    (CPU job)  -> data/<cond>/train.jsonl, configs
    scripts/run_loop_onestep.sh <cond> with RUN=loop-onestep2  (H200 x2)  -> runs/loop-onestep2/ckpt/<cond>

Why: runs/loop-onestep showed that one fresh-AdamW step (lr 2e-5, the 128 rows as one batch) moves the held-out loop
rate from 35.5% to 81-92%, so loop rate is a sensitive read-out in this regime and the arms differ only in their rows.
Its two matched controls cannot say whether top - ctrl is larger than the spread between matched draws, and nothing
says whether the effect grows with the attribution score.
Conditions (128 rows each, same recipe as runs/loop-onestep, train seed 42):
  ctrl_c, ctrl_d  two more independent matched draws for the qnorm top-128 (scripts/loop_sft.py::qplan matcher, match
                  seeds 3 and 4; pool excludes top, ctrl_a, ctrl_b and each other)
  band2           the next 128 rows by qnorm rank after top that no control (ctrl_a..ctrl_d) uses (rank range recorded)
  ctrl_band2      matched draw for band2 (same matcher, match seed 5; pool excludes every row above)
Matching covariates and balance criterion as runs/loop-sft-qnorm (BALANCED, standardised by the matched set's SD).
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, get, now, put, run_path, sha  # noqa: E402
from loop_sft import BALANCED, row_covariates  # noqa: E402

RUN = 'loop-onestep2'
SOURCE = 'runs/loop-attr-32k/contrast-b300-loop-qnorm-full.npy'
K = 128


def matcher(target, cov, nbr_k=50, iters=40000):
    L = np.stack([np.log(cov['target_tokens']), cov['nll'], np.log1p(cov['think_max']), np.log1p(cov['think_total'])], 1)
    L = L / L[target].std(0)
    R = np.stack([cov[b] for b in BALANCED], 1)
    S = R[target].std(0)

    def loss(v):
        return float((((R[target].mean(0) - R[v].mean(0)) / S) ** 2).sum())

    def match(pool, seed):
        rng = np.random.default_rng(seed)
        used = ~pool.copy()
        out = {}
        for t in rng.permutation(target):
            d = ((L - L[t]) ** 2).sum(1)
            d[used] = np.inf
            j = int(np.argmin(d))
            out[int(t)] = j
            used[j] = True
        v = np.array([out[int(t)] for t in target])
        nbr = []
        for t in target:
            d = ((L - L[t]) ** 2).sum(1)
            d[~pool] = np.inf
            nbr.append(np.argsort(d, kind='stable')[:nbr_k])
        cur, inset = loss(v), set(v.tolist())
        for _ in range(iters):
            i = int(rng.integers(len(target)))
            j = int(rng.choice(nbr[i]))
            if j in inset:
                continue
            old = v[i]
            v[i] = j
            new = loss(v)
            if new < cur:
                inset.discard(int(old))
                inset.add(j)
                cur = new
            else:
                v[i] = old
        assert len(set(v.tolist())) == len(target) and pool[v].all()
        return v

    def balance(v):
        return {b: float((R[target, j].mean() - R[v, j].mean()) / S[j]) for j, b in enumerate(BALANCED)}
    return match, balance


def plan():
    d = run_path(RUN)
    d.mkdir(exist_ok=True)
    f = d / 'plan.json'
    assert not f.exists(), 'plan is frozen'
    c = np.load(ROOT / SOURCE)
    q = get(run_path('loop-sft-qnorm') / 'plan.json')
    order = np.argsort(-c, kind='stable')
    top = order[:K]
    assert [int(x) for x in top] == q['conditions']['top']
    cov, patched = row_covariates()
    pool = np.ones(len(c), bool)
    for k in ['top', 'ctrl_a', 'ctrl_b']:
        pool[q['conditions'][k]] = False
    match, bal = matcher(top, cov)
    cc = match(pool, 3)
    pool[cc] = False
    cd = match(pool, 4)
    pool[cd] = False
    band2 = np.array([x for x in order[K:] if pool[x]][:K])
    rank = np.empty(len(c), int)
    rank[order] = np.arange(1, len(c) + 1)
    band2_ranks = [int(rank[band2].min()), int(rank[band2].max())]
    pool[band2] = False
    match2, bal2 = matcher(band2, cov)
    cb2 = match2(pool, 5)
    conds = {'ctrl_c': cc, 'ctrl_d': cd, 'band2': band2, 'ctrl_band2': cb2}
    labels = get(run_path('loop-train-labels-32k') / 'rows.json')
    loopy = np.zeros(len(c), bool)
    loopy[labels['loop']['row_ids']] = True
    old = {k: np.array(q['conditions'][k]) for k in ['top', 'ctrl_a', 'ctrl_b']}

    def describe(v):
        return {'contrast_sum': float(c[v].sum()), **{f'{b}_mean': float(cov[b][v].mean()) for b in BALANCED},
                'loop_rows': int(loopy[v].sum()), 'truncated_rows': int(patched[v].sum())}
    put(f, {'at': now(), 'definition': __doc__, 'source': SOURCE, 'source_sha256': sha(ROOT / SOURCE), 'K': K,
            'conditions': {k: [int(x) for x in v] for k, v in conds.items()}, 'seeds': {k: 42 for k in conds},
            'balance_smd': {'ctrl_c_vs_top': bal(cc), 'ctrl_d_vs_top': bal(cd), 'ctrl_a_vs_top': bal(old['ctrl_a']),
                            'ctrl_b_vs_top': bal(old['ctrl_b']), 'ctrl_band2_vs_band2': bal2(cb2)},
            'describe': {k: describe(v) for k, v in (conds | old).items()},
            'band2_rank_range': band2_ranks, 'recipe': 'identical to runs/loop-onestep (one AdamW step, lr 2e-5, 128 rows as one global batch)'})
    print(json.dumps({k: describe(v) for k, v in (conds | old).items()}, indent=0))
    print('band2 ranks', band2_ranks)
    print(json.dumps({'ctrl_c': bal(cc), 'ctrl_d': bal(cd), 'ctrl_band2': bal2(cb2)}))


if __name__ == '__main__':
    {'plan': plan}[sys.argv[1]](*sys.argv[2:])
