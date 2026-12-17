"""Score same-prefix query gradients against a B300 trajectory index, on all rows or on the reliable rows only.

    rescore_index.py <query-run> <dest-run> --index base|32k --rows all|reliable [--reference <run>]
    (B300, profile trajectory-b300)

Index  base: runs/trajectory-index/factors (every target token of every row, 40,960-token windows).
       32k:  runs/trajectory-index-32k/factors (rows that the upstream 32K truncation cuts, recomputed on the kept tokens).
Rows   all:      the 9,437 trajectories.
       reliable: the 7,558 rows that the upstream truncation (runs/trajectory-index-32k/truncation-plan.json) leaves
                 whole, so the base-index gradient is exactly what training saw.  The curvature (G^T G) and the damping
                 are built from these rows only, as if they were the whole index.
Solve  per layer (G^T G + damping)^{-1} q, damping = damping_multiplier x trace(G^T G) / dim: the rule behind the
       historic damping in runs/behavior-scale-b300/curvature-summary.json (its ratio to the historic value is recorded).
--relatif: also the per-row self-influence s_i = sum_layers g_i^T (G^T G + damping)^{-1} g_i and
       t_i = sum_layers ||(G^T G + damping)^{-1} g_i||^2 (Barshan et al. 2020, RelatIF), written with
       exact_relatif = exact / sqrt(s) and exact_relatif_theta = exact / sqrt(t).
--reference <run>: also solve on all rows of the loaded index and compare with runs/<run>/scores-b300.npz, a check that
       this code path reproduces the earlier scores; no scores are written if it fails.
Query gradients: runs/<query-run>/grads-b300 (written by contrast_attr.py), checked against its query-pack.json, which
is copied unchanged to the destination run.
Writes runs/<dest-run>/scores-b300.npz (fields of contrast_attr.py; index_ids = the scored rows) and scores-b300.json.
"""
import argparse
import shutil
import sys
from pathlib import Path
from types import ModuleType

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import load_file

# lorif/__init__ eagerly imports the SciPy-dependent LDS evaluator (no SciPy in the vllm image); only the factor
# submodule is needed (same stub as trajectory_b300_pilot.py).
lorif = ModuleType('lorif')
lorif.__path__ = [str(Path(__file__).resolve().parents[1] / 'assets/lorif/src/lorif')]
sys.modules['lorif'] = lorif

from attribution_compat import require_cuda_profile  # noqa: E402
from common import ROOT, get, now, progress, put, run_path, sha, state  # noqa: E402
from lorif.factors import Factors  # noqa: E402

INDEXES = {'base': (run_path('trajectory-index') / 'factors', ROOT / 'configs/trajectory-index.json'),
           '32k': (run_path('trajectory-index-32k') / 'factors', ROOT / 'configs/trajectory-index-32k.json')}
PLAN = run_path('trajectory-index-32k') / 'truncation-plan.json'
N = 9437


def load_index(index_dir, manifest, cfg_sha):
    total = manifest['num_examples']
    data = {}
    for l in manifest['layers']:
        data[l['name']] = Factors(*(torch.empty((total, d, l['factor_rank']), device='cuda', dtype=torch.bfloat16)
                                    for d in (l['projected_input_dim'], l['projected_output_dim'])))
    pos = 0
    for i, s in enumerate(manifest['shards']):
        path = index_dir / s['file']
        assert s['index'] == i and pos == s['start'] < s['end'] and s['config_sha256'] == cfg_sha
        assert path.stat().st_size == s['bytes'] and sha(path) == s['sha256']
        with safe_open(path, framework='pt') as f:
            meta = f.metadata()
            assert meta['config_sha256'] == cfg_sha and (int(meta['start']), int(meta['end'])) == (s['start'], s['end'])
            assert meta['profile_id'] == manifest['metadata']['profile_id'] == 'trajectory-b300'
            for l in manifest['layers']:
                for side in ('left', 'right'):
                    target = getattr(data[l['name']], side)[s['start']:s['end']]
                    source = f.get_tensor(l['key'] + '.' + side)
                    assert source.shape == target.shape and source.dtype == target.dtype
                    target.copy_(source)
        pos = s['end']
    assert pos == total
    return data


def load_queries(query_run, dest):
    src_pack = run_path(query_run) / 'query-pack.json'
    pack_sha = sha(src_pack)
    if not (dest / 'query-pack.json').exists() or sha(dest / 'query-pack.json') != pack_sha:
        shutil.copyfile(src_pack, dest / 'query-pack.json')
    assert sha(dest / 'query-pack.json') == pack_sha
    rows, meta = [], []
    for j, s in enumerate(get(src_pack)['samples']):
        f = run_path(query_run) / 'grads-b300' / f'{j:04d}.safetensors'
        m = get(f.with_suffix('.json'))
        assert m['sample_id'] == s['id'] and m['pack_sha256'] == pack_sha
        vals = load_file(f)  # safetensors returns keys sorted; keep the query pack's scope order (= contrast_attr.py)
        assert set(vals) <= set(s['scopes'])
        for scope in [x for x in s['scopes'] if x in vals]:
            rows.append(vals[scope])
            meta.append((s['id'], scope, m['nll'][scope], m['ntok'][scope]))
    return torch.stack(rows).double().cuda(), meta, pack_sha


def damped_solve(g, block, mult, dim, relatif=False, chunk=2048):
    gram = g.T @ g
    damping = float(torch.trace(gram)) * mult / dim
    gram.diagonal().add_(damping)
    chol = torch.linalg.cholesky(gram)
    w = torch.cholesky_solve(block.T.contiguous(), chol).T
    residual = float((w @ gram - block).norm() / block.norm().clamp_min(1e-15))
    if residual > 1e-7:
        raise ValueError(f'inaccurate solve {residual}')
    out = {'exact': w @ g.T, 'dot': block @ g.T, 'damping': damping, 'residual': residual}
    if relatif:  # per index row, in column chunks: g_i^T H^{-1} g_i and ||H^{-1} g_i||^2
        self_inf = torch.empty(len(g), dtype=torch.float64, device=g.device)
        theta = torch.empty_like(self_inf)
        for a0 in range(0, len(g), chunk):
            gt = g[a0:a0 + chunk].T.contiguous()
            wg = torch.cholesky_solve(gt, chol)
            self_inf[a0:a0 + chunk] = (wg * gt).sum(0)
            theta[a0:a0 + chunk] = (wg * wg).sum(0)
            if a0 == 0:
                k = min(64, gt.shape[1])
                out['self_residual'] = float((gram @ wg[:, :k] - gt[:, :k]).norm() / gt[:, :k].norm().clamp_min(1e-15))
                if out['self_residual'] > 1e-7:
                    raise ValueError(f"inaccurate self-influence solve {out['self_residual']}")
            del gt, wg
        out.update(self_influence=self_inf, theta_sq=theta)
    return out


def compare_reference(ref_run, meta, exact_all):
    ref = np.load(run_path(ref_run) / 'scores-b300.npz')
    pos = {(str(x), str(y)): i for i, (x, y) in enumerate(zip(ref['row_sample'], ref['row_scope']))}
    keys = [(x[0], x[1]) for x in meta]
    if set(keys) != set(pos) or len(keys) != len(pos) or not (ref['index_ids'] == np.arange(N)).all():
        return {'reference': f'runs/{ref_run}/scores-b300.npz', 'passed': False, 'reason': 'query rows or index ids differ'}
    a, b = exact_all, ref['exact'].astype(np.float64)[[pos[k] for k in keys]]
    rel = float(np.abs(a - b).max() / np.abs(b).max())
    corr = [float(np.corrcoef(x, y)[0, 1]) for x, y in zip(a, b)]
    ok = rel < 1e-3 and min(corr) > 0.9999
    return {'reference': f'runs/{ref_run}/scores-b300.npz', 'reference_sha256': sha(run_path(ref_run) / 'scores-b300.npz'),
            'same_row_order': keys == [(str(x), str(y)) for x, y in zip(ref['row_sample'], ref['row_scope'])],
            'max_abs_diff_over_max_abs': rel, 'min_row_correlation': min(corr), 'passed': ok}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('query_run')
    ap.add_argument('dest_run')
    ap.add_argument('--index', choices=sorted(INDEXES), required=True)
    ap.add_argument('--rows', choices=['all', 'reliable'], required=True)
    ap.add_argument('--reference')
    ap.add_argument('--relatif', action='store_true')
    a = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    identity = require_cuda_profile('trajectory-b300')
    dest = run_path(a.dest_run)
    dest.mkdir(parents=True, exist_ok=True)
    state(a.dest_run, 'running', 'load_queries', gpu=identity['gpu_name'])
    q, meta, pack_sha = load_queries(a.query_run, dest)
    index_dir, cfg_path = INDEXES[a.index]
    cfg_sha = sha(cfg_path)
    manifest = get(index_dir / 'manifest.json')
    assert manifest['metadata']['index_config_sha256'] == cfg_sha and manifest['num_examples'] == N
    layers = manifest['layers']
    dims = [l['projected_input_dim'] * l['projected_output_dim'] for l in layers]
    assert q.shape[1] == sum(dims)
    if a.rows == 'reliable':
        affected = {x['row'] for x in get(PLAN)['affected']}
        ids = np.array([r for r in range(N) if r not in affected])
        assert len(ids) == N - len(affected) == 7558
        sel = torch.as_tensor(ids, device='cuda')
    else:
        ids, sel = np.arange(N), None
    state(a.dest_run, 'running', 'load_index', index=a.index, rows=a.rows)
    factors = load_index(index_dir, manifest, cfg_sha)
    cv = get(run_path('behavior-scale-b300') / 'curvature-summary.json')
    historic = {row['layer']: row['damping'] for row in cv['layers']}
    mult = cv['options']['damping_multiplier']
    exact = torch.zeros((len(q), len(ids)), dtype=torch.float64, device='cuda')
    dot = torch.zeros_like(exact)
    exact_all = torch.zeros((len(q), N), dtype=torch.float64, device='cuda') if a.reference else None
    self_inf = torch.zeros(len(ids), dtype=torch.float64, device='cuda')
    theta_sq = torch.zeros_like(self_inf)
    checks = []
    offset = 0
    state(a.dest_run, 'running', 'regularized_solve', index=a.index, rows=a.rows)
    for i, (layer, dim) in enumerate(zip(layers, dims)):
        name = layer['name']
        g = factors.pop(name).to(dtype=torch.float32).dense().flatten(1).double()
        block = q[:, offset:offset + dim].contiguous()
        check = {'layer': name, 'base_damping': historic[name]}
        if a.reference:
            r_all = damped_solve(g, block, mult, dim)
            exact_all += r_all['exact']
            check.update(all_rows_damping=r_all['damping'], all_rows_ratio=r_all['damping'] / historic[name],
                         all_rows_residual=r_all['residual'])
            del r_all
        gs = g if sel is None else g[sel]
        r = damped_solve(gs, block, mult, dim, relatif=a.relatif)
        exact += r['exact']
        dot += r['dot']
        check.update(damping=r['damping'], damping_ratio=r['damping'] / historic[name], solve_residual=r['residual'])
        if a.relatif:
            self_inf += r['self_influence']
            theta_sq += r['theta_sq']
            check['self_influence_residual'] = r['self_residual']
        checks.append(check)
        del g, gs, block, r
        offset += dim
        if (i + 1) % 8 == 0 or i + 1 == len(layers):
            progress(a.dest_run, i + 1, len(layers), 'regularized_solve', layer=name)
    exact, dot = exact.cpu().numpy(), dot.cpu().numpy()
    assert np.isfinite(exact).all() and np.isfinite(dot).all()
    ratios = np.array([c['damping_ratio'] for c in checks])
    info = {'at': now(), 'identity': identity, 'query_run': a.query_run, 'pack_sha256': pack_sha,
            'index': str(index_dir.relative_to(ROOT)), 'index_config_sha256': cfg_sha, 'rows_mode': a.rows,
            'truncation_plan_sha256': sha(PLAN) if a.rows == 'reliable' else None,
            'rows': len(meta), 'index_size': int(len(ids)),
            'damping_ratio_over_base': {'min': float(ratios.min()), 'median': float(np.median(ratios)),
                                        'max': float(ratios.max())},
            'solve_checks': checks}
    out = dest / 'scores-b300.npz'
    tmp = dest / 'scores-b300.partial.npz'  # written before any check, so a failed check keeps the computation
    extra = {}
    if a.relatif:
        s_i, t_i = self_inf.cpu().numpy(), theta_sq.cpu().numpy()
        assert np.isfinite(s_i).all() and (s_i > 0).all() and np.isfinite(t_i).all() and (t_i > 0).all()
        extra = {'self_influence': s_i, 'theta_norm_sq': t_i,
                 'exact_relatif': (exact / np.sqrt(s_i)[None]).astype(np.float32),
                 'exact_relatif_theta': (exact / np.sqrt(t_i)[None]).astype(np.float32)}
        q_ = lambda x: {k: float(np.quantile(x, v)) for k, v in (('min', 0), ('p10', .1), ('median', .5), ('p90', .9), ('max', 1))}
        info['relatif'] = {'self_influence': q_(s_i), 'theta_norm_sq': q_(t_i),
                           'definition': 'exact_relatif = exact / sqrt(sum_l g_i^T H_l^{-1} g_i); '
                                         'exact_relatif_theta = exact / sqrt(sum_l ||H_l^{-1} g_i||^2)'}
    np.savez_compressed(tmp, exact=exact.astype(np.float32), dot=dot.astype(np.float32),
                        row_sample=np.array([x[0] for x in meta]), row_scope=np.array([x[1] for x in meta]),
                        nll=np.array([x[2] for x in meta]), ntok=np.array([x[3] for x in meta]), index_ids=ids, **extra)
    if a.reference:
        try:
            info['reference_check'] = compare_reference(a.reference, meta, exact_all.cpu().numpy())
        except Exception as e:  # noqa: BLE001
            info['reference_check'] = {'passed': False, 'reason': repr(e)}
        print('REFERENCE', info['reference_check'], flush=True)
        if not info['reference_check']['passed']:
            tmp.replace(dest / 'scores-b300.failed.npz')
            put(dest / 'scores-b300.failed.json', info)
            state(a.dest_run, 'failed', 'reference_check', finished_at=now())
            raise SystemExit('reference check failed')
    tmp.replace(out)
    info['scores_sha256'] = sha(out)
    put(dest / 'scores-b300.json', info)
    state(a.dest_run, 'running', 'b300_scored', scored_at=now())
    print('DONE', out, len(ids), 'rows; damping ratio median', float(np.median(ratios)), flush=True)


if __name__ == '__main__':
    main()
