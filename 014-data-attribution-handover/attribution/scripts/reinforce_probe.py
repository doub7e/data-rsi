"""Scaling check of the general turn-level probe: REINFORCE on the first segment over existing generations
(criteria frozen in runs/loop-reinforce/run.json).

Why: runs/loop-mcadv-32k (M2) showed that the label-only MC-advantage probe predicts the one-step arms at the arm level
(rho12 0.872) but its row ranking is dominated by trajectory sampling noise (split-half 0.073 at 176 trajectories);
post hoc, the first 512 tokens carried most of the arm signal.  For a fixed generation budget, A = R - V(0) on the first
segment (no rollouts) is cheaper per unit of information than rollout values, and ~1,200 full generations of the
released checkpoint with the same sampler already exist.

Trajectories (no new generation; same model, sampler T 0.6 / top_p 0.95 / top_k 20):
  * runs/loop-resample: the 11 query prefixes x 48 resamples, R from runs/loop-mcadv/relabel.json (loop at E = 12,288);
  * runs/loop-onestep-eval/base_b300: all 33 evaluation contexts (12 in-sample x 16, 21 held-out x 24; budget E),
    R = 1[label == 'loop'].  (runs/loop-sft-eval/base is NOT used: same seeds, it shares a median of 129 initial tokens
    with base_b300.)
Per trajectory j of context g: A_j = R_j - V0_loo(g) (leave-one-out loop rate over all of g's trajectories in the pack);
query gradient 'pi_seg0' = grad of -sum_{t < min(512, n)} log pi(y_t) (sampling policy, scripts/mcadv_grads.py).
    c_i = mean over contexts g of mean_{j in g} A_j S_(j,i);   c_i > 0 = loop-promoting.
Variants: all 33 contexts (primary), the 11 query prefixes, the 21 held-out contexts, the 12 in-sample contexts.

    reinforce_probe.py pack      (CPU) -> runs/loop-reinforce/query-pack.json
    reinforce_probe.py evaluate  (CPU) -> runs/loop-reinforce-32k/result.json, result.txt
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import get, now, put, run_path, sha  # noqa: E402

RUN = 'loop-reinforce'
E, SEG = 12288, 512


def pack():
    from loop_sft_eval import label
    d = run_path(RUN)
    d.mkdir(exist_ok=True)
    assert not (d / 'query-pack.json').exists(), 'pack is frozen'
    rel = get(run_path('loop-mcadv') / 'relabel.json')
    out = []
    for g, R in sorted(rel['groups'].items()):
        sd = run_path('loop-resample') / 'samples' / g
        prompt = get(sd / 'prompt.json')['prompt_token_ids']
        for j in range(48):
            c = get(sd / f's{j:03d}.json')['completion_token_ids'][:E]
            out.append({'id': f'resample/{g}/s{j:03d}', 'group': g, 'source': 'loop-resample', 'R': int(R[j]),
                        'prompt_ids': prompt, 'completion_ids': c[:SEG], 'n_completion': len(c), 'scopes': {'pi_seg0': [[0, min(SEG, len(c))]]}})
    root = run_path('loop-onestep-eval') / 'base_b300'
    plan = get(root / 'resample-plan.json')
    assert plan['sampling'] == {'temperature': 0.6, 'top_p': 0.95, 'top_k': 20, 'max_tokens': E}
    split = {}
    for ctx in plan['contexts']:
        split[ctx['id']] = ctx['split']
        sd = root / 'samples' / ctx['id']
        prompt = get(sd / 'prompt.json')['prompt_token_ids']
        for j in range(ctx['n']):
            rec = get(sd / f's{j:03d}.json')
            assert rec['seed'] == ctx['seed_base'] + j and len(rec['completion_token_ids']) <= E
            c = rec['completion_token_ids']
            out.append({'id': f"base_b300/{ctx['id']}/s{j:03d}", 'group': ctx['id'], 'source': 'base_b300', 'R': int(label(rec)[0] == 'loop'),
                        'prompt_ids': prompt, 'completion_ids': c[:SEG], 'n_completion': len(c), 'scopes': {'pi_seg0': [[0, min(SEG, len(c))]]}})
    by = defaultdict(list)
    for s in out:
        by[s['group']].append(s)
    for g, ss in by.items():
        tot = sum(s['R'] for s in ss)
        for s in ss:
            s['V0_loo'] = (tot - s['R']) / (len(ss) - 1)
            s['A'] = s['R'] - s['V0_loo']
            s['split'] = split.get(g)
    put(d / 'query-pack.json', {'at': now(), 'definition': __doc__, 'E': E, 'segment': SEG, 'samples': out,
                                'contexts': {g: {'n': len(ss), 'loop_rate': sum(s['R'] for s in ss) / len(ss), 'split': split.get(g),
                                                 'query_prefix': g in rel['groups']} for g, ss in sorted(by.items())}})
    print(len(out), 'trajectories over', len(by), 'contexts;', sum(s['R'] for s in out), 'loops')


def evaluate():
    from loop_sf_local import partial_spearman
    from loop_sf_query import row_tokens
    from loop_analysis import row_think_max
    from loop_sft_eval import label
    from mcadv_probe import SELECTED, midrank_spearman
    d = run_path(RUN + '-32k')
    z = np.load(d / 'scores-b300.npz')
    assert (z['index_ids'] == np.arange(9437)).all() and set(map(str, z['row_scope'])) == {'pi_seg0'}
    S = z['exact'].astype(np.float64)
    pk = get(run_path(RUN) / 'query-pack.json')
    meta = {s['id']: s for s in pk['samples']}
    sids = [str(s) for s in z['row_sample']]
    assert sorted(sids) == sorted(meta), 'incomplete cohort'
    ctxs = pk['contexts']

    def probe(keep_ctx, parity=None):
        by = defaultdict(list)
        for i, sid in enumerate(sids):
            g = meta[sid]['group']
            if g in keep_ctx:
                by[g].append(i)
        parts = []
        for g, idx in sorted(by.items()):
            idx = sorted(idx, key=lambda i: sids[i])
            if parity is not None:
                idx = idx[parity::2]
            A = np.array([meta[sids[i]]['A'] for i in idx])
            parts.append(A @ S[idx] / len(idx))
        return np.mean(parts, 0)
    sets = {'all33': set(ctxs), 'query11': {g for g, c in ctxs.items() if c['query_prefix']},
            'heldout21': {g for g, c in ctxs.items() if c['split'] == 'heldout'}, 'insample12': {g for g, c in ctxs.items() if c['split'] == 'insample'}}
    probes = {k: probe(v) for k, v in sets.items()}
    rel = {}
    for k, v in sets.items():
        r = midrank_spearman(probe(v, 0), probe(v, 1))
        rel[k] = {'rows_split_half': r, 'rows_spearman_brown_full': 2 * r / (1 + r) if r > -1 else None}
    probes['mcadv_pi'] = np.load(run_path('loop-mcadv-32k') / 'contrast-mcadv_pi.npy')
    probes['hazard'] = np.load(run_path('loop-hazard-attr-32k') / 'contrast-hazard-exact.npy')
    for k in sets:
        np.save(d / f'contrast-{k}.npy', probes[k])
    tt = row_tokens()
    _, think_tot = row_think_max(9437, 'loop-train-labels-32k')
    conds = {}
    for f in ['loop-onestep', 'loop-onestep2', 'loop-hzstep']:
        conds |= get(run_path(f) / 'plan.json')['conditions']
    conds.pop('top_s2', None)
    arms = sorted(conds)
    keep7 = [a for a in arms if a not in SELECTED]

    def P(x):
        return {a: float(len(conds[a]) * (tt[conds[a]] * x[conds[a]]).sum() / tt[conds[a]].sum()) for a in arms}
    Lf = {a: float((tt[conds[a]] * think_tot[conds[a]]).sum() / tt[conds[a]].sum()) for a in arms}
    plan = get(run_path('loop-sft-eval') / 'base' / 'resample-plan.json')
    held = [c for c in plan['contexts'] if c['split'] == 'heldout']
    assert len({c['n'] for c in held}) == 1
    roots = {a: r for r in ['loop-onestep-eval', 'loop-onestep2-eval', 'loop-hzstep-eval'] for a in conds if (run_path(r) / a / 'samples').exists()}
    Y = {a: np.array([sum(label(get(run_path(roots[a]) / a / 'samples' / c['id'] / f's{j:03d}.json'))[0] == 'loop' for j in range(c['n'])) for c in held]) for a in arms}
    tot = {a: int(Y[a].sum()) for a in arms}
    draws = np.random.default_rng(0).integers(0, len(held), (2000, len(held)))
    out = {'at': now(), 'definition': __doc__, 'reliability': rel, 'tests': {}, 'pred': {}}
    for k, x in probes.items():
        p = P(x)
        out['pred'][k] = p
        b12, b7 = [], []
        for dr in draws:
            c = {a: int(Y[a][dr].sum()) for a in arms}
            b12.append(midrank_spearman([p[a] for a in arms], [c[a] for a in arms]))
            b7.append(midrank_spearman([p[a] for a in keep7], [c[a] for a in keep7]))
        out['tests'][k] = {'rho12': midrank_spearman([p[a] for a in arms], [tot[a] for a in arms]), 'rho12_ci95': np.nanquantile(b12, [.025, .975]).tolist(),
                           'rho7_unselected': midrank_spearman([p[a] for a in keep7], [tot[a] for a in keep7]), 'rho7_ci95': np.nanquantile(b7, [.025, .975]).tolist(),
                           'partial12_given_length': partial_spearman([p[a] for a in arms], [tot[a] for a in arms], [Lf[a] for a in arms]),
                           'random_lt_ctrl_a': bool(p['random'] < p['ctrl_a']),
                           'rows_spearman_vs_hazard': midrank_spearman(x, probes['hazard']), 'rows_spearman_vs_mcadv_pi': midrank_spearman(x, probes['mcadv_pi']),
                           'top128_overlap_hazard': int(len(set(np.argsort(-x)[:128]) & set(np.argsort(-probes['hazard'])[:128])))}
    r = rel['all33']['rows_spearman_brown_full']
    out['decision'] = 'R1' if r >= 0.5 else 'R2' if r >= 0.25 else 'R3'
    put(d / 'result.json', out)
    lines = [f"loop-reinforce  {out['at']}  decision {out['decision']} (all33 row reliability, Spearman-Brown {r:.3f})"]
    for k, v in rel.items():
        lines.append(f"  reliability {k:<10} split-half {v['rows_split_half']:+.3f}  full {v['rows_spearman_brown_full']:+.3f}")
    for k, t in out['tests'].items():
        lines.append(f"  {k:<10} rho12 {t['rho12']:+.3f} [{t['rho12_ci95'][0]:+.2f},{t['rho12_ci95'][1]:+.2f}]  rho7 {t['rho7_unselected']:+.3f} "
                     f"[{t['rho7_ci95'][0]:+.2f},{t['rho7_ci95'][1]:+.2f}]  partial|len {t['partial12_given_length']:+.3f}  random<ctrl_a {t['random_lt_ctrl_a']}  "
                     f"rows~hazard {t['rows_spearman_vs_hazard']:+.3f}  rows~mcadv {t['rows_spearman_vs_mcadv_pi']:+.3f}  top128&hazard {t['top128_overlap_hazard']}")
    (d / 'result.txt').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    {'pack': pack, 'evaluate': evaluate}[sys.argv[1]]()
