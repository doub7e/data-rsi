"""Whole-row dense vs stored-rank gradients for the invalid-escape query (runs/escape-row-dense).

    escape_row_dense.py panel                    (no GPU)  -> runs/escape-row-dense/panel.json
    escape_row_dense.py <worker> <n_workers>     (B300)    -> runs/escape-row-dense/rows-w<worker>/<row>.npz, solve-w<worker>.json

Question: the trajectory index stores each row gradient as per-layer rank-4 bf16 factors of the token-mean projected
gradient over all retained targets (scripts/trajectory_index_32k.py, collector.factors(4)).  The row-level escape
retrieval failed (pool AUROC 0.572, runs/escape-attr-32k).  Is the signal lost to the token mean (present neither
dense nor compressed) or to the rank-4 storage (present in the dense row gradient)?
Panel (seed 0, frozen before any score): all 136 gold rows + 500 non-gold pool rows drawn uniformly
(runs/escape-train-labels-32k/rows.json).
Per row: the replay of the 32K index (rows cut by the upstream 32K limit: kept segments and spans of
runs/trajectory-index-32k/truncation-plan.json, one window; other rows: make_inputs over all assistant targets, window
limit 40960 as configs/trajectory-index.json), trajectory_b300_pilot.project -> dense projected gradient (token mean over
all retained targets).  Stored: scores W @ g for 'dense' and for the dense reconstruction of collector.factors(r) (the
published routine, bf16 factors) for r = 4, 16, 32; W = the escape-attr query rows preconditioned against the 32K index
(scripts/escape_span_attr.py::precondition, checked against runs/escape-attr-32k exact scores); row NLL, target tokens,
per-rank kept gradient energy.
Check (in the analysis): the recomputed rank-4 scores reproduce the stored index scores of the panel rows.
"""
import os
import random
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, get, now, put, run_path, sha  # noqa: E402

RUN = 'escape-row-dense'
RANKS = [4, 16, 32]
N_POOL = 500


def panel():
    d = run_path(RUN)
    d.mkdir(exist_ok=True)
    f = d / 'panel.json'
    assert not f.exists(), 'panel is frozen'
    rows = get(run_path('escape-train-labels-32k') / 'rows.json')
    gold = sorted(r['row'] for r in rows if r['gold'])
    pool = sorted(r['row'] for r in rows if r['pool'] and not r['gold'])
    rng = random.Random(0)
    rng.shuffle(pool)
    put(f, {'at': now(), 'seed': 0, 'gold': gold, 'pool_non_gold': sorted(pool[:N_POOL]),
            'rows': sorted(gold + pool[:N_POOL]), 'labels_sha256': sha(run_path('escape-train-labels-32k') / 'rows.json')})
    print(len(gold), len(pool[:N_POOL]))


def compute(worker, n_workers):
    import torch
    from attribution_compat import require_cuda_profile
    from escape_span_attr import precondition
    torch.backends.cuda.matmul.allow_tf32 = False
    identity = require_cuda_profile('trajectory-b300')
    dest = run_path(RUN)
    out_dir = dest / f'rows-w{worker}'
    out_dir.mkdir(exist_ok=True)
    sel = get(dest / 'panel.json')
    todo = [r for i, r in enumerate(sel['rows']) if i % n_workers == worker]
    W, meta, qpack_sha, rel, names = precondition(dest)
    put(dest / f'solve-w{worker}.json', {'at': now(), 'identity': identity, 'query_pack_sha256': qpack_sha, 'query_rows': len(meta),
                                          'reproduces_escape_attr_32k_rel_max_diff': rel, 'passed': rel < 1e-4})
    print('SOLVE', worker, rel, flush=True)
    if rel >= 1e-4:
        raise SystemExit(f'preconditioned queries do not reproduce the index scores: {rel}')
    from behavior_scale_b300 import model_collector
    from collect import Rows
    from completion_b300_attribution import INDEX
    from trajectory_b300_pilot import make_inputs, project
    model, collector, _ = model_collector(get(INDEX / 'manifest.json'))
    cfg = get(ROOT / 'configs/trajectory-index.json')
    aff = {x['row']: x for x in get(run_path('trajectory-index-32k') / 'truncation-plan.json')['affected']}
    rows = Rows()
    bounds = {}
    for t in rows.turns:
        bounds.setdefault(t['row'], []).append((t['start'], t['end']))
    t0 = time.time()
    for j, r in enumerate(todo):
        f = out_dir / f'{r:04d}.npz'
        if f.exists():
            continue
        if r in aff:
            a = aff[r]
            ids = rows.table['ids'][r].as_py()
            inputs = [([t for lo, hi in a['segments'] for t in ids[lo:hi]], tuple(tuple(x) for x in a['spans']))]
        else:
            inputs = make_inputs(rows, r, sorted(bounds[r]), cfg['window_limit'])
        loss, count = project(model, collector, inputs)
        g = torch.cat([collector.gradients[k].reshape(-1).float() for k in names])
        assert torch.isfinite(g).all()
        reps, energy = {'dense': g}, {}
        for rank in RANKS:
            fac = collector.factors(rank)
            parts = []
            for k in names:
                left, right = fac[k]
                parts.append((left.float().cuda() @ right.float().cuda().T).reshape(-1))
            h = torch.cat(parts)
            assert h.shape == g.shape
            reps[str(rank)] = h
            energy[str(rank)] = float(1 - (h - g).double().square().sum() / g.double().square().sum())
        collector.gradients.clear()
        S = torch.stack([W @ reps[k] for k in ['dense'] + [str(x) for x in RANKS]]).double().cpu().numpy()
        tmp = out_dir / f'{r:04d}.partial.npz'
        np.savez(tmp, scores=S, reps=np.array(['dense'] + [str(x) for x in RANKS]), nll=loss, target_tokens=count,
                 windows=len(inputs), energy=np.array([energy[str(x)] for x in RANKS]), cut_row=r in aff)
        os.replace(tmp, f)
        put(dest / f'progress-w{worker}.json', {'done': j + 1, 'total': len(todo), 'stage': 'dense_row_gradients',
                                                 'updated_at': now(), 'seconds': round(time.time() - t0)})
        print('ROW', worker, j + 1, len(todo), r, round(loss, 4), count, [round(energy[str(x)], 3) for x in RANKS], flush=True)
    print('DONE', worker, flush=True)


if __name__ == '__main__':
    if sys.argv[1] == 'panel':
        panel()
    else:
        compute(int(sys.argv[1]), int(sys.argv[2]))
