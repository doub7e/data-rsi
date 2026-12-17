"""Per-sample LoRIF scores for natural same-prefix resamples.

For every (sample, scope) in runs/<run>/query-pack.json we compute the projected gradient of the
mean token NLL over the scope's completion spans (prompt and earlier completion tokens are context
only), then score it against a complete LoRIF index with the damped empirical Gauss-Newton solve
already used in this node (`same_prefix_attribution.solve`).

Scores are linear in the query gradient, so any contrast (mean positive minus mean negative within
a prefix, split halves, reweighting) is computed afterwards from the per-sample score rows.

    contrast_attr.py <run> <h200|b300>

query-pack.json:
  {"samples": [{"id", "group", "label", "prompt_ids", "completion_ids",
                "scopes": {"<scope>": [[a, b], ...]}}]}      # spans index completion tokens
Output: runs/<run>/scores-<hw>.npz with exact[Q, N], dot[Q, N], row_sample, row_scope, nll, ntok.
"""
import os
import sys

import numpy as np
import torch
from safetensors.torch import load_file, save_file

from attribution_compat import require_attribution_compatibility, require_cuda_profile
from common import CONFIG, get, progress, put, run_path, sha, state, now
from same_prefix_attribution import solve


def setup(run, hardware):
    dest = run_path(run)
    if hardware == 'h200':
        from collect import Collector, model_and_attention
        from behavior_scale_h200 import scoped_gradient
        from tbv2_attribution import index_snapshot, stage_factors
        import tbv2_attribution as base

        calibration = get(run_path('pilot') / 'result.json')['projection']
        layers = calibration['layers']
        names = [layer['name'] for layer in layers]
        model, attention = model_and_attention()
        assert attention == 'flash_attention_2'
        collector = Collector(model)
        identity = require_cuda_profile('turn-h200')
        identity.update(model_revision=CONFIG['model_revision'],
                        projection_sha256_by_module=collector.projection_hashes)
        require_attribution_compatibility(get(run_path('index') / 'attribution-identity.json')['identity'], identity)

        def vector(sid, ids, spans):
            return scoped_gradient(model, collector, {'ids': ids, 'id': sid}, spans, names)

        def index():
            base.RUN, base.DEST = run, dest
            shards, ids = index_snapshot()
            assert len(ids) == 19968
            return ids, stage_factors(shards, layers, len(ids), calibration['turns_ledger_sha256'])

        cv = get(run_path('behavior-native-parser-attribution') / 'curvature-summary.json')
        release = lambda: None
    else:
        from behavior_scale_b300 import model_collector
        from completion_b300_attribution import INDEX, load_factors
        from trajectory_b300_pilot import project
        require_cuda_profile('trajectory-b300')
        manifest = get(INDEX / 'manifest.json')
        assert manifest['num_examples'] == 9437
        layers = manifest['layers']
        names = [layer['name'] for layer in layers]
        model, collector, identity = model_collector(manifest)

        def vector(sid, ids, spans):
            end = spans[-1][1]
            assert end <= 40960, 'query longer than one window'
            loss, n = project(model, collector, [(ids[:end], tuple(tuple(s) for s in spans))])
            assert n == sum(b - a for a, b in spans)
            return torch.cat([collector.gradients[k].reshape(-1) for k in names]).cpu(), loss

        def index():
            factors, ledger = load_factors(manifest, run=run)
            assert sorted(ledger) == list(range(9437))
            return list(range(9437)), factors

        cv = get(run_path('behavior-scale-b300') / 'curvature-summary.json')
    return layers, identity, vector, index, cv, model, collector


def main(run, hardware):
    torch.set_num_threads(4)
    torch.manual_seed(CONFIG['projection_seed'])
    torch.backends.cuda.matmul.allow_tf32 = False
    dest = run_path(run)
    pack_file = dest / 'query-pack.json'
    pack = get(pack_file)
    pack_sha = sha(pack_file)
    state(run, 'running', f'{hardware}_setup')
    layers, identity, vector, index, cv, model, collector = setup(run, hardware)
    dims = [l['projected_input_dim'] * l['projected_output_dim'] for l in layers]
    D = sum(dims)
    cache = dest / f'grads-{hardware}'
    cache.mkdir(exist_ok=True)
    rows, meta = [], []
    samples = pack['samples']
    for j, s in enumerate(samples):
        f = cache / f'{j:04d}.safetensors'
        mark = f.with_suffix('.json')
        if f.exists() and mark.exists() and get(mark)['sample_id'] == s['id'] and get(mark)['pack_sha256'] == pack_sha:
            vals = load_file(f)
            m = get(mark)
        else:
            p, c = s['prompt_ids'], s['completion_ids']
            ids, n = p + c, len(p)
            vals, m = {}, {'sample_id': s['id'], 'pack_sha256': pack_sha, 'nll': {}, 'ntok': {}}
            done_spans = {}
            for scope, spans in s['scopes'].items():
                abs_spans = [(n + a, n + b) for a, b in spans if b > a]
                if not abs_spans:
                    continue
                key = tuple(abs_spans)
                if key in done_spans:  # identical span set (e.g. think == full for capped replies)
                    vals[scope] = vals[done_spans[key]].clone()  # safetensors refuses shared storage
                    m['nll'][scope] = m['nll'][done_spans[key]]
                    m['ntok'][scope] = m['ntok'][done_spans[key]]
                    continue
                done_spans[key] = scope
                g, loss = vector(s['id'], ids, abs_spans)
                if not torch.isfinite(g).all() or g.numel() != D:
                    raise ValueError(f"bad gradient {s['id']} {scope}")
                vals[scope] = g.float().contiguous()
                m['nll'][scope] = float(loss)
                m['ntok'][scope] = sum(b - a for a, b in abs_spans)
            tmp = f.with_suffix('.partial')
            save_file(vals, str(tmp))
            os.replace(tmp, f)
            put(mark, m)
        for scope in vals:
            rows.append(vals[scope])
            meta.append((s['id'], scope, m['nll'][scope], m['ntok'][scope]))
        progress(run, j + 1, len(samples), f'{hardware}_sample_gradients', sample=s['id'])
        print('GRAD', j + 1, len(samples), s['id'], flush=True)
    for h in getattr(collector, 'handles', []):
        h.remove()
    del model, collector
    torch.cuda.empty_cache()
    state(run, 'running', f'{hardware}_load_index')
    ids, factors = index()
    q = torch.stack(rows)[None].double().cuda()  # [1, Q, D]
    exact, dot, checks = solve(run, q, dims, layers, ids, factors, cv)
    out = dest / f'scores-{hardware}.npz'
    tmp = dest / f'scores-{hardware}.partial.npz'
    np.savez_compressed(tmp, exact=exact[0].astype(np.float32), dot=dot[0].astype(np.float32),
                        row_sample=np.array([x[0] for x in meta]), row_scope=np.array([x[1] for x in meta]),
                        nll=np.array([x[2] for x in meta]), ntok=np.array([x[3] for x in meta]),
                        index_ids=np.array(ids))
    os.replace(tmp, out)
    put(dest / f'scores-{hardware}.json', {'at': now(), 'pack_sha256': pack_sha, 'identity': identity,
                                          'rows': len(meta), 'index_size': len(ids), 'solve_checks': checks[:3],
                                          'scores_sha256': sha(out)})
    state(run, 'succeeded' if hardware == 'b300' or not (dest / 'need-b300').exists() else 'running',
          f'{hardware}_scored', finished_at=now())
    print('DONE', out, flush=True)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
