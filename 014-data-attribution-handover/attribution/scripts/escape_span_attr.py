"""Score training spans with the invalid-escape queries: span-level dilution test (B300, profile trajectory-b300).

    escape_span_attr.py <worker> <n_workers>   -> runs/escape-span-attr/{units-w<worker>/<unit>.npz, solve-w<worker>.json,
                                                  progress-w<worker>.json}

1. Preconditioned queries.  Every query row of runs/escape-attr (grads-b300, all samples and scopes, pack order) is
   solved against the 32K-patched trajectory index exactly as scripts/rescore_index.py does (per layer
   w_l = q_l (G_l^T G_l + damping I)^{-1}, damping = multiplier x trace / dim, all 9,437 rows), giving W [Q, D].
   Check: W g_row over the whole index must reproduce runs/escape-attr-32k/scores-b300.npz 'exact' (max abs diff /
   max abs < 1e-4), else the job stops before any span is scored.
2. Span gradients.  For each unit of runs/escape-span-attr/span-pack.json assigned to this worker (unit index mod
   n_workers), one forward over the index rendering of its row up to ctx_end and one token-mean CE backward per scope
   (scripts/behavior_scale_b300.py::shared_scopes, the projection of the index), giving g [D]; stored: W g (scores of
   every query row) per scope, the scope NLL and token count, and the sites_all gradient in bfloat16.
   Check on this worker's first unit: shared_scopes agrees with a separate scripts/trajectory_b300_pilot.py::project
   on the 'turn' scope (relative L2 < 1e-3).
A span score s = g^T H^{-1} q is the influence-style alignment of training on that span with the query row; contrasts
(pos - neg, unit-normalised per pair with the index-level norms) are formed in scripts/escape_span_analysis.py.
"""
import os
import sys
import time
from pathlib import Path

import numpy as np
import pyarrow as pa
import torch
from safetensors.torch import save_file

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rescore_index import INDEXES, N, load_index, load_queries  # noqa: E402  (installs the lorif stub)
from attribution_compat import require_cuda_profile  # noqa: E402
from common import get, now, put, run_path, sha, state  # noqa: E402
from escape_span_pack import PLAN, row_ids  # noqa: E402

RUN = 'escape-span-attr'


def precondition(dest):
    q, meta, pack_sha = load_queries('escape-attr', dest)
    index_dir, cfg_path = INDEXES['32k']
    cfg_sha = sha(cfg_path)
    manifest = get(index_dir / 'manifest.json')
    assert manifest['metadata']['index_config_sha256'] == cfg_sha and manifest['num_examples'] == N
    layers = manifest['layers']
    dims = [l['projected_input_dim'] * l['projected_output_dim'] for l in layers]
    assert q.shape[1] == sum(dims)
    factors = load_index(index_dir, manifest, cfg_sha)
    mult = get(run_path('behavior-scale-b300') / 'curvature-summary.json')['options']['damping_multiplier']
    W = torch.empty((len(q), sum(dims)), dtype=torch.float32, device='cuda')
    exact = torch.zeros((len(q), N), dtype=torch.float64, device='cuda')
    off = 0
    for layer, dim in zip(layers, dims):
        g = factors.pop(layer['name']).to(dtype=torch.float32).dense().flatten(1).double()
        gram = g.T @ g
        gram.diagonal().add_(float(torch.trace(gram)) * mult / dim)
        w = torch.cholesky_solve(q[:, off:off + dim].T.contiguous(), torch.linalg.cholesky(gram)).T
        exact += w @ g.T
        W[:, off:off + dim] = w.float()
        off += dim
        del g, gram, w
    ref = np.load(run_path('escape-attr-32k') / 'scores-b300.npz')
    assert list(map(str, ref['row_sample'])) == [m[0] for m in meta] and list(map(str, ref['row_scope'])) == [m[1] for m in meta]
    e = exact.cpu().numpy()
    rel = float(np.abs(e - ref['exact']).max() / np.abs(ref['exact']).max())
    del q, exact, factors
    torch.cuda.empty_cache()
    return W, meta, pack_sha, rel, [l['name'] for l in layers]


def main(worker, n_workers):
    torch.backends.cuda.matmul.allow_tf32 = False
    identity = require_cuda_profile('trajectory-b300')
    dest = run_path(RUN)
    out_dir = dest / f'units-w{worker}'
    out_dir.mkdir(parents=True, exist_ok=True)
    pack_file = dest / 'span-pack.json'
    pack_sha = sha(pack_file)
    units = [u for i, u in enumerate(get(pack_file)['units']) if i % n_workers == worker]
    W, meta, qpack_sha, rel, names = precondition(dest)
    put(dest / f'solve-w{worker}.json', {'at': now(), 'identity': identity, 'query_pack_sha256': qpack_sha,
                                          'query_rows': len(meta), 'reproduces_escape_attr_32k_rel_max_diff': rel,
                                          'passed': rel < 1e-4})
    print('SOLVE', worker, rel, flush=True)
    if rel >= 1e-4:
        raise SystemExit(f'preconditioned queries do not reproduce the index scores: {rel}')
    from behavior_scale_b300 import model_collector, shared_scopes
    from completion_b300_attribution import INDEX
    from trajectory_b300_pilot import project
    model, collector, _ = model_collector(get(INDEX / 'manifest.json'))
    aff = {x['row']: x for x in get(PLAN)['affected']}
    ids_col = pa.ipc.open_file(pa.memory_map(str(run_path('prepare') / 'rows.arrow'), 'r')).read_all()['ids']
    checked = None
    t0 = time.time()
    for j, u in enumerate(units):
        f = out_dir / f"{u['id']}.npz"
        if f.exists():
            continue
        ids = row_ids(ids_col, u['row'], aff)[:u['ctx_end']]
        scopes = list(u['scopes'])
        res = {}

        def consume(spans, grads, loss, count):
            g = torch.cat([grads[k].reshape(-1).float() for k in names])
            res[spans] = (g, loss, count)

        uniq = []  # identical span sets (e.g. sites_all == sites_valid for a valid-only turn) share one backward
        for k in scopes:
            key = tuple(tuple(s) for s in u['scopes'][k])
            if key not in uniq:
                uniq.append(key)
        shared_scopes(model, collector, ids, uniq, consume)
        rows = {}
        for k in scopes:
            g, loss, count = res[tuple(tuple(s) for s in u['scopes'][k])]
            assert torch.isfinite(g).all() and count == u['site_tokens'][k]
            rows[k] = (g, loss, count)
        if checked is None:
            ref_loss, ref_count = project(model, collector, [(ids, tuple(tuple(s) for s in u['scopes']['turn']))])
            ref = torch.cat([collector.gradients[k].reshape(-1).float() for k in names])
            collector.gradients.clear()
            checked = {'unit': u['id'], 'relative_l2': float((ref - rows['turn'][0]).norm() / ref.norm()),
                       'loss_abs_error': abs(ref_loss - rows['turn'][1])}
            put(dest / f'shared-check-w{worker}.json', checked)
            if checked['relative_l2'] >= 1e-3:
                raise SystemExit(f'shared_scopes disagrees with project: {checked}')
        S = torch.stack([W @ rows[k][0] for k in scopes]).double().cpu().numpy()
        tmp = out_dir / f"{u['id']}.partial.npz"
        np.savez(tmp, scores=S, scopes=np.array(scopes), nll=np.array([rows[k][1] for k in scopes]),
                 ntok=np.array([rows[k][2] for k in scopes]), span_pack_sha256=pack_sha)
        os.replace(tmp, f)
        save_file({'sites_all': rows['sites_all'][0].to(torch.bfloat16).cpu().contiguous()}, str(out_dir / f"{u['id']}.sites_all.safetensors"))
        put(dest / f'progress-w{worker}.json', {'done': j + 1, 'total': len(units), 'stage': 'span_gradients',
                                                 'updated_at': now(), 'seconds': round(time.time() - t0)})
        print('UNIT', worker, j + 1, len(units), u['id'], u['kind'], flush=True)
    put(dest / 'query-rows.json', [{'sample': m[0], 'scope': m[1]} for m in meta])
    print('DONE', worker, flush=True)


if __name__ == '__main__':
    main(int(sys.argv[1]), int(sys.argv[2]))
