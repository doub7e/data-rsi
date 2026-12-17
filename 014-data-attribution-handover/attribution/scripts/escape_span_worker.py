"""Span-level worker v2 for the invalid-escape dilution test (B300, profile trajectory-b300).

    escape_span_worker.py <worker> <n_workers>   -> runs/escape-span-attr/{units-w<worker>/<unit>.npz, solve-w<worker>.json,
                                                    shared-check-w<worker>.json, progress-w<worker>.json}

Same computation as scripts/escape_span_attr.py (whose preconditioner it imports unchanged), except the check on the
first unit.  v1 required shared_scopes to match one separate project() on the 'turn' scope to relative L2 < 1e-3; on
15-32K-token contexts both workers measured 0.013 with identical loss (runs/escape-span-attr/attempts/w*-...114847Z.log),
while the same check on 64 tokens is exactly 0 (runs/behavior-scale-b300/shared-backward-check.json): long-context bf16
backward on B300 is not bitwise deterministic.  v2 measures that noise floor: project() twice (ref1, ref2) and
shared_scopes; pass if rel(shared, ref1) <= 2 * rel(ref1, ref2) + 1e-4 (a real disagreement with a deterministic
replay fails).  Score-level agreement of W @ g between shared and ref1 is recorded too.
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
from escape_span_attr import precondition  # noqa: E402
from escape_span_pack import PLAN, row_ids  # noqa: E402

RUN = 'escape-span-attr'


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
            refs = []
            for _ in range(2):
                ref_loss, ref_count = project(model, collector, [(ids, tuple(tuple(s) for s in u['scopes']['turn']))])
                refs.append((torch.cat([collector.gradients[k].reshape(-1).float() for k in names]), ref_loss))
                collector.gradients.clear()
            (r1, l1), (r2, l2) = refs
            sh = rows['turn'][0]

            def rel(x, y):
                return float((x - y).norm() / y.norm())
            s1, s_sh = W @ r1, W @ sh
            checked = {'unit': u['id'], 'tokens': len(ids), 'turn_tokens': rows['turn'][2],
                       'relative_l2_shared_vs_ref1': rel(sh, r1), 'relative_l2_shared_vs_ref2': rel(sh, r2),
                       'relative_l2_ref2_vs_ref1': rel(r2, r1), 'loss_abs_error': abs(l1 - rows['turn'][1]),
                       'loss_ref_abs_error': abs(l1 - l2), 'score_relative_l2_shared_vs_ref1': rel(s_sh, s1),
                       'score_relative_l2_ref2_vs_ref1': rel(W @ r2, s1)}
            checked['passed'] = checked['relative_l2_shared_vs_ref1'] <= 2 * checked['relative_l2_ref2_vs_ref1'] + 1e-4
            put(dest / f'shared-check-w{worker}.json', checked)
            print('SHARED-CHECK', worker, checked, flush=True)
            if not checked['passed']:
                raise SystemExit(f'shared_scopes disagrees with project beyond the replay noise: {checked}')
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
