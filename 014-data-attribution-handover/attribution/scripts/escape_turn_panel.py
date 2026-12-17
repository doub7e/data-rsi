"""Turn-level retrieval of invalid-escape turns among all training turns (runs/escape-turn-panel).

    escape_turn_panel.py panel                  (no GPU)  -> runs/escape-turn-panel/panel.json
    escape_turn_panel.py <worker> <n_workers>   (B300)    -> runs/escape-turn-panel/units-w<worker>/<unit>.npz, solve-w<worker>.json

Question: the span test (runs/escape-span-attr) scored invalid-escape turns only against turns that write valid
backslashes.  Does the same query rank invalid-escape turns high among *all* training turns, and does a rank-4 turn
gradient (the storage of a LoRIF turn index) keep that ranking?
Panel (seed 0, frozen before any score): every kept turn with >= 1 invalid escape (pos, 176; same turns as the span
pack) + 2,000 turns drawn uniformly without replacement from all kept supervised turns of the 9,437 rows (random;
a random turn that happens to contain an invalid escape is labelled pos-in-random and kept).  Kept turns and their
spans: scripts/escape_span_pack.py::turn_spans (index rendering of runs/trajectory-index-32k; boundary turns keep
their kept prefix, turns after the boundary or with 0 kept tokens are not training turns).  Labels per turn from
runs/escape-train-labels-32k/turns.jsonl (turns absent there have no backslash opportunity).
Per unit: one forward over the row rendering up to the end of the turn, trajectory_b300_pilot.project on the turn's
kept target span (token-mean NLL) -> dense projected gradient g; scores W @ g for g dense and for the dense
reconstruction of collector.factors(r), r = 4, 16 (published routine, bf16 factors); W = escape-attr query rows
preconditioned against the 32K index (scripts/escape_span_attr.py::precondition, checked).
"""
import json
import os
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import get, now, put, run_path, sha  # noqa: E402

RUN = 'escape-turn-panel'
N_RANDOM = 2000
RANKS = [4, 16]


def panel():
    from escape_span_pack import PLAN, turn_spans
    d = run_path(RUN)
    d.mkdir(exist_ok=True)
    f = d / 'panel.json'
    assert not f.exists(), 'panel is frozen'
    aff = {x['row']: x for x in get(PLAN)['affected']}
    spans = defaultdict(list)
    for line in open(run_path('prepare') / 'turns.jsonl'):
        x = json.loads(line)
        spans[x['row']].append((x['start'], x['end']))
    kept = []
    for r in sorted(spans):
        for k, (s, e) in enumerate(turn_spans(spans, r, aff)):
            if e > s:
                kept.append((r, k, s, e))
    lab = {(x['row'], x['turn']): x for x in map(json.loads, open(run_path('escape-train-labels-32k') / 'turns.jsonl'))}
    gold = {x['row'] for x in get(run_path('escape-train-labels-32k') / 'rows.json') if x['gold']}
    pos = [(r, k) for (r, k), x in lab.items() if x['opp_invalid'] > 0]
    where = {(r, k): (s, e) for r, k, s, e in kept}
    assert all(p in where for p in pos)
    rng = random.Random(0)
    rand = rng.sample(range(len(kept)), N_RANDOM)
    units = []
    for kind, keys in [('pos', sorted(pos)), ('random', sorted((kept[i][0], kept[i][1]) for i in rand))]:
        for r, k in keys:
            s, e = where[(r, k)]
            x = lab.get((r, k), {})
            units.append({'id': f'{kind}-r{r:04d}-t{k:03d}', 'kind': kind, 'row': r, 'turn': k, 'span': [s, e], 'ctx_end': e,
                          'turn_tokens': e - s, 'n_invalid': x.get('opp_invalid', 0), 'n_valid': x.get('opp_valid', 0),
                          'gold_row': r in gold, 'cut_row': r in aff})
    put(f, {'at': now(), 'seed': 0, 'kept_turns': len(kept), 'n_pos': len(pos), 'n_random': N_RANDOM,
            'random_with_invalid': sum(u['kind'] == 'random' and u['n_invalid'] > 0 for u in units),
            'random_with_backslash': sum(u['kind'] == 'random' and u['n_invalid'] + u['n_valid'] > 0 for u in units),
            'labels_sha256': sha(run_path('escape-train-labels-32k') / 'turns.jsonl'), 'truncation_plan_sha256': sha(PLAN),
            'units': units})
    print(len(kept), len(pos), N_RANDOM)


def compute(worker, n_workers):
    import pyarrow as pa
    import torch
    from attribution_compat import require_cuda_profile
    from escape_span_attr import precondition
    from escape_span_pack import PLAN, row_ids
    torch.backends.cuda.matmul.allow_tf32 = False
    identity = require_cuda_profile('trajectory-b300')
    dest = run_path(RUN)
    out_dir = dest / f'units-w{worker}'
    out_dir.mkdir(exist_ok=True)
    pfile = dest / 'panel.json'
    psha = sha(pfile)
    units = [u for i, u in enumerate(get(pfile)['units']) if i % n_workers == worker]
    W, meta, qpack_sha, rel, names = precondition(dest)
    put(dest / f'solve-w{worker}.json', {'at': now(), 'identity': identity, 'query_pack_sha256': qpack_sha, 'query_rows': len(meta),
                                          'reproduces_escape_attr_32k_rel_max_diff': rel, 'passed': rel < 1e-4})
    print('SOLVE', worker, rel, flush=True)
    if rel >= 1e-4:
        raise SystemExit(f'preconditioned queries do not reproduce the index scores: {rel}')
    from behavior_scale_b300 import model_collector
    from completion_b300_attribution import INDEX
    from trajectory_b300_pilot import project
    model, collector, _ = model_collector(get(INDEX / 'manifest.json'))
    aff = {x['row']: x for x in get(PLAN)['affected']}
    ids_col = pa.ipc.open_file(pa.memory_map(str(run_path('prepare') / 'rows.arrow'), 'r')).read_all()['ids']
    reps = ['dense'] + [str(r) for r in RANKS]
    t0 = time.time()
    for j, u in enumerate(units):
        f = out_dir / f"{u['id']}.npz"
        if f.exists():
            continue
        ids = row_ids(ids_col, u['row'], aff)[:u['ctx_end']]
        loss, count = project(model, collector, [(ids, (tuple(u['span']),))])
        assert count == u['turn_tokens']
        g = torch.cat([collector.gradients[k].reshape(-1).float() for k in names])
        assert torch.isfinite(g).all()
        vecs, energy = {'dense': g}, []
        for rank in RANKS:
            fac = collector.factors(rank)
            h = torch.cat([(fac[k][0].float().cuda() @ fac[k][1].float().cuda().T).reshape(-1) for k in names])
            vecs[str(rank)] = h
            energy.append(float(1 - (h - g).double().square().sum() / g.double().square().sum()))
        collector.gradients.clear()
        S = torch.stack([W @ vecs[k] for k in reps]).double().cpu().numpy()
        tmp = out_dir / f"{u['id']}.partial.npz"
        np.savez(tmp, scores=S, reps=np.array(reps), nll=loss, ntok=count, energy=np.array(energy), panel_sha256=psha)
        os.replace(tmp, f)
        put(dest / f'progress-w{worker}.json', {'done': j + 1, 'total': len(units), 'stage': 'turn_gradients',
                                                 'updated_at': now(), 'seconds': round(time.time() - t0)})
        print('UNIT', worker, j + 1, len(units), u['id'], round(loss, 4), count, [round(x, 3) for x in energy], flush=True)
    print('DONE', worker, flush=True)


if __name__ == '__main__':
    if sys.argv[1] == 'panel':
        panel()
    else:
        compute(int(sys.argv[1]), int(sys.argv[2]))
