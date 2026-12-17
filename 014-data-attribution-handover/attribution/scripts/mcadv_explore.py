"""Post-hoc diagnostics of runs/loop-mcadv-32k (NOT pre-registered; written after result.json existed).

    mcadv_explore.py  (CPU) -> runs/loop-mcadv-32k/exploratory.json, exploratory.txt

1. Bootstrap (paired 21 contexts, 2,000 draws, seed 0; integer loop totals) intervals of rho12 and rho7 for mcadv_pi and the
   hazard query.
2. Which segment carries the arm signal: mcadv_pi restricted to segment 0 / segment 1 / segments >= 2.
3. Row-level split-half reliability of the hazard query (its 219 samples split even/odd within prefix), to compare with the
   mcadv_pi trajectory split (0.073), and Spearman-Brown projections.
4. Top-rows overlap between mcadv_pi and hazard (top 128 loop-promoting rows).
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import get, now, put, run_path  # noqa: E402
from loop_sf_query import row_tokens  # noqa: E402
from loop_sft_eval import label  # noqa: E402
from mcadv_probe import SELECTED, midrank_spearman  # noqa: E402


def main():
    d = run_path('loop-mcadv-32k')
    z = np.load(d / 'scores-b300.npz')
    S = z['exact'].astype(np.float64)
    row = {(str(a), str(b)): i for i, (a, b) in enumerate(zip(z['row_sample'], z['row_scope']))}
    vals = get(run_path('loop-mcadv') / 'values.json')['samples']
    groups = sorted({v['group'] for v in vals.values()})

    def probe(segs=None, sids=None):
        per = {}
        for sid, v in vals.items():
            if sids is not None and sid not in sids:
                continue
            w = v['A']['all']
            per[sid] = sum((w[k] * S[row[(sid, f'pi_seg{k}')]] for k in range(len(w)) if segs is None or k in segs), np.zeros(S.shape[1]))
        return np.mean([np.mean([per[s] for s in per if vals[s]['group'] == g], 0) for g in groups], 0)
    tt = row_tokens()
    conds = {}
    for f in ['loop-onestep', 'loop-onestep2', 'loop-hzstep']:
        conds |= get(run_path(f) / 'plan.json')['conditions']
    conds.pop('top_s2', None)
    arms = sorted(conds)
    keep7 = [a for a in arms if a not in SELECTED]

    def P(x):
        return {a: float(len(conds[a]) * (tt[conds[a]] * x[conds[a]]).sum() / tt[conds[a]].sum()) for a in arms}
    hz = np.load(run_path('loop-hazard-attr-32k') / 'contrast-hazard-exact.npy')
    probes = {'mcadv_pi': probe(), 'seg0_only': probe({0}), 'seg1_only': probe({1}), 'seg2plus_only': probe({2, 3}), 'hazard': hz}
    plan = get(run_path('loop-sft-eval') / 'base' / 'resample-plan.json')
    held = [c for c in plan['contexts'] if c['split'] == 'heldout']
    roots = {a: r for r in ['loop-onestep-eval', 'loop-onestep2-eval', 'loop-hzstep-eval'] for a in conds if (run_path(r) / a / 'samples').exists()}
    Y = {a: np.array([sum(label(get(run_path(roots[a]) / a / 'samples' / c['id'] / f's{j:03d}.json'))[0] == 'loop' for j in range(c['n'])) for c in held]) for a in arms}
    tot = {a: int(Y[a].sum()) for a in arms}
    out = {'at': now(), 'definition': __doc__, 'post_hoc': True, 'arm_tests': {}}
    draws = np.random.default_rng(0).integers(0, len(held), (2000, len(held)))
    for k, x in probes.items():
        p = P(x)
        r12 = midrank_spearman([p[a] for a in arms], [tot[a] for a in arms])
        r7 = midrank_spearman([p[a] for a in keep7], [tot[a] for a in keep7])
        b12, b7 = [], []
        for dr in draws:
            c = {a: int(Y[a][dr].sum()) for a in arms}
            b12.append(midrank_spearman([p[a] for a in arms], [c[a] for a in arms]))
            b7.append(midrank_spearman([p[a] for a in keep7], [c[a] for a in keep7]))
        out['arm_tests'][k] = {'rho12': r12, 'rho12_ci95': np.nanquantile(b12, [.025, .975]).tolist(),
                               'rho7': r7, 'rho7_ci95': np.nanquantile(b7, [.025, .975]).tolist(), 'random_lt_ctrl_a': bool(p['random'] < p['ctrl_a'])}
    # row-level split-half reliability
    order = defaultdict(list)
    for sid in sorted(vals):
        order[vals[sid]['group']].append(sid)
    even = {s for g in order for s in order[g][0::2]}
    odd = {s for g in order for s in order[g][1::2]}
    r_mc = midrank_spearman(probe(sids=even), probe(sids=odd))
    zh = np.load(run_path('loop-hazard-attr-32k') / 'scores-b300.npz')
    Sh = zh['exact'].astype(np.float64)
    hs = [str(s) for s in zh['row_sample']]
    hg = defaultdict(list)
    for i, s in enumerate(hs):
        hg[s.split('/')[0]].append(i)
    he = -np.mean([Sh[idx[0::2]].mean(0) for idx in hg.values()], 0)
    ho = -np.mean([Sh[idx[1::2]].mean(0) for idx in hg.values()], 0)
    r_hz = midrank_spearman(he, ho)

    def sb(r, k):
        return k * r / (1 + (k - 1) * r)
    out['row_reliability'] = {
        'mcadv_pi_even_vs_odd': r_mc, 'mcadv_pi_full_spearman_brown': sb(r_mc, 2), 'trajectories': len(vals),
        'hazard_even_vs_odd': r_hz, 'hazard_full_spearman_brown': sb(r_hz, 2), 'hazard_samples': len(hs),
        'mcadv_trajectories_for_reliability_0.8': float(len(vals) * (0.8 * (1 - sb(r_mc, 2)) / (sb(r_mc, 2) * 0.2))) if r_mc > 0 else None}
    mc = probes['mcadv_pi']
    out['top128_overlap_with_hazard'] = int(len(set(np.argsort(-mc)[:128]) & set(np.argsort(-hz)[:128])))
    out['row_spearman_with_hazard'] = midrank_spearman(mc, hz)
    put(d / 'exploratory.json', out)
    lines = [f"loop-mcadv-32k exploratory (post hoc)  {out['at']}"]
    for k, r in out['arm_tests'].items():
        lines.append(f"  {k:<14} rho12 {r['rho12']:+.3f} [{r['rho12_ci95'][0]:+.2f},{r['rho12_ci95'][1]:+.2f}]  rho7 {r['rho7']:+.3f} [{r['rho7_ci95'][0]:+.2f},{r['rho7_ci95'][1]:+.2f}]  random<ctrl_a {r['random_lt_ctrl_a']}")
    lines.append('  row reliability ' + json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in out['row_reliability'].items()}))
    lines.append(f"  top-128 overlap with hazard {out['top128_overlap_with_hazard']}, row Spearman {out['row_spearman_with_hazard']:+.3f}")
    (d / 'exploratory.txt').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
