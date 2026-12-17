"""Decompose B300 trajectory-level contrast scores into per-assistant-turn scores.

    turn_decompose_b300.py <run> <scope> <kind> <rows-json>

The contrast query q = sum_i w_i g_i (same weights as contrast_analysis.contrast) is preconditioned once with
the trajectory index curvature (per-layer (G^T G + damping)^{-1}, the same solve as the full-index scores).
For each requested training row, every assistant turn's projected mean-NLL gradient (same B300 collector,
context truncated to the 40,960-token window like the turn index) is dotted with H^{-1} q.
Trajectory score ~= sum_t (n_t / N) * turn_score_t (the trajectory index uses one mean over all target tokens).
Writes runs/<run>/turn-decompose-<scope>-<kind>.json
"""
import json
import sys
from collections import defaultdict

import numpy as np
import pyarrow as pa
import torch
from safetensors.torch import load_file

from common import get, now, progress, put, run_path, state
from contrast_analysis import contrast, load


def main(run, scope, kind, rows_file):
    torch.backends.cuda.matmul.allow_tf32 = False
    dest = run_path(run)
    pack = get(dest / 'query-pack.json')
    sc = load(run, 'b300')
    ref, used = contrast(sc, pack, scope, select=lambda s: s['kind'] == kind)  # full-index contrast scores
    sid_to_j = {s['id']: j for j, s in enumerate(pack['samples'])}
    from behavior_scale_b300 import model_collector
    from completion_b300_attribution import INDEX, load_factors
    from trajectory_b300_pilot import project
    manifest = get(INDEX / 'manifest.json')
    layers = manifest['layers']
    names = [l['name'] for l in layers]
    dims = [l['projected_input_dim'] * l['projected_output_dim'] for l in layers]
    q = None
    weights = defaultdict(float)
    # rebuild per-sample weights exactly as contrast() weights the score rows
    meta = {s['id']: s for s in pack['samples']}
    groups = defaultdict(lambda: {'pos': [], 'neg': []})
    for i, (sid, sp) in enumerate(zip(sc['sample'], sc['scope'])):
        s = meta[sid]
        if sp != scope or s['kind'] != kind:
            continue
        groups[s['group']]['pos' if s['label'] == 1 else 'neg'].append(sid)
    ok = {g: v for g, v in groups.items() if v['pos'] and v['neg']}
    for g, v in ok.items():
        for sid in v['pos']:
            weights[sid] += 1 / len(v['pos']) / len(ok)
        for sid in v['neg']:
            weights[sid] -= 1 / len(v['neg']) / len(ok)
    state(run, 'running', 'turn_decompose_query')
    for sid, w in weights.items():
        g = load_file(dest / 'grads-b300' / f'{sid_to_j[sid]:04d}.safetensors')[scope].double().cuda()
        q = g * w if q is None else q + g * w
    factors, ledger = load_factors(manifest, run=run)
    cv = get(run_path('behavior-scale-b300') / 'curvature-summary.json')
    historic = {row['layer']: row['damping'] for row in cv.get('stats', cv.get('layers', []))}
    pre = []
    check = np.zeros(9437)
    off = 0
    for name, dim in zip(names, dims):
        G = factors.pop(name).to(dtype=torch.float32).dense().flatten(1).double()
        gram = G.T @ G
        gram.diagonal().add_(historic[name])
        block = q[off:off + dim]
        wl = torch.cholesky_solve(block[:, None], torch.linalg.cholesky(gram))[:, 0]
        check += (G @ wl).cpu().numpy()
        pre.append(wl)
        off += dim
        del G, gram
    pre = torch.cat(pre)
    agree = float(np.corrcoef(check, ref)[0, 1])
    print('preconditioned query reproduces full-index contrast: corr', agree, flush=True)
    assert agree > 0.999, agree
    del factors
    torch.cuda.empty_cache()
    model, collector, identity = model_collector(manifest)
    table = pa.ipc.open_file(pa.memory_map(str(run_path('prepare') / 'rows.arrow'), 'r')).read_all()
    by_row = defaultdict(list)
    with open(run_path('prepare') / 'turns.jsonl') as f:
        for line in f:
            t = json.loads(line)
            by_row[t['row']].append(t)
    targets = get(rows_file) if isinstance(rows_file, str) else rows_file
    rows = [int(r) for r in targets['rows']]
    out = {'at': now(), 'run': run, 'scope': scope, 'kind': kind, 'query_check_corr': agree,
           'rows': {}, 'definition': __doc__}
    total = sum(len(by_row[r]) for r in rows)
    done = 0
    for r in rows:
        ids = table['ids'][r].as_py()
        turns = sorted(by_row[r], key=lambda t: t['message_index'])
        recs = []
        for k, t in enumerate(turns):
            a, b = t['start'], t['end']
            left = max(0, b - 40960)
            loss, n = project(model, collector, [(ids[left:b], ((a - left, b - left),))])
            g = torch.cat([collector.gradients[nm].reshape(-1) for nm in names]).double()
            recs.append({'k': k, 'mi': t['message_index'], 'ntok': b - a, 'nll': loss,
                         'score': float(g @ pre), 'context_truncated': left > 0})
            done += 1
            progress(run, done, total, 'turn_decompose', row=r)
        N = sum(x['ntok'] for x in recs)
        for x in recs:
            x['contribution'] = x['score'] * x['ntok'] / N
        out['rows'][str(r)] = {'index_score': float(ref[r]), 'reconstructed': sum(x['contribution'] for x in recs),
                               'turns': recs}
        print('ROW', r, 'index', round(float(ref[r]), 5), 'recon', round(out['rows'][str(r)]['reconstructed'], 5),
              'top turn', max(recs, key=lambda x: x['contribution'])['k'], flush=True)
        put(dest / f'turn-decompose-{scope}-{kind}.json', out)
    state(run, 'succeeded', 'turn_decompose_done', finished_at=now())


if __name__ == '__main__':
    main(*sys.argv[1:5])
