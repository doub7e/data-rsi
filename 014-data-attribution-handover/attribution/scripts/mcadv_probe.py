"""General turn-level LoRIF probe with Monte-Carlo advantages (criteria frozen in runs/loop-mcadv/run.json).

Only a turn-level behaviour label is used: R = 1 if scripts/loop_sft_eval.py::label says 'loop' at the evaluation budget
E = 12,288 completion tokens (the budget of the 12 one-step arms), else 0 ('act' and 'other' both 0).  No token is named.

Trajectories: the 11 query prefixes of runs/loop-hazard-attr; per prefix 16 of the 48 original resamples
(runs/loop-resample/samples), drawn uniformly WITHOUT looking at labels (numpy seed 20261208), truncated at E.
For trajectory j with checkpoints 0 < t_1 < ... < t_K (t in {512, 2048, 4096}, t < its length):
    V(0)   = leave-one-out loop rate of its prefix over the other 47 resamples (relabelled at E),
    V(t_k) = mean R over N = 8 fresh on-policy rollouts from prompt + y[:t_k] (T 0.6, top_p 0.95, top_k 20, budget E - t_k),
    V(end) = R_j.
Segment k = [t_k, t_{k+1}) is one macro-action with advantage A_k = V(t_{k+1}) - V(t_k); E[sum_k A_k grad log pi(seg_k)] =
grad P(loop) under the sampling policy pi when V is exact.  The query differentiates the ACTUAL decoding policy
(log pi = log softmax over the top-k/top-p support of z/T; scripts/mcadv_grads.py, scopes 'pi_seg<k>' = grad of
-sum_{t in seg k} log pi(y_t)); 'nll_seg<k>' (T = 1 token NLL, sum) is the secondary variant.  LoRIF scores are linear in the
query, so segments are scored once and weighted afterwards:
    score_j(i) = sum_k A_k S_(j,k),i      (S > 0: upweighting row i raises sum_{t in seg k} log pi(y_t))
    c_i = mean over the 11 prefixes of the mean over the prefix's 16 trajectories of score_j(i);  c_i > 0 = loop-promoting.
Reliability (reported before the arm test): row Spearman of the probe from rollouts 0-3 vs 4-7 (value noise) and from the
even vs odd drawn trajectories of each prefix (trajectory noise).

    mcadv_probe.py pack     (CPU)  -> runs/loop-mcadv/query-pack.json + rollout-plan.json
    mcadv_probe.py values   (CPU)  -> runs/loop-mcadv/values.json (V, A; also split-half V from rollouts 0-3 / 4-7)
    mcadv_probe.py evaluate (CPU)  -> runs/loop-mcadv-32k/result.json, result.txt
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import get, now, put, run_path  # noqa: E402

RUN = 'loop-mcadv'
E = 12288
CHECKPOINTS = [512, 2048, 4096]
N_ROLL = 8
PER_PREFIX = 16
SEED_BASE = 3500000000
SELECTED = ['top', 'bottom', 'band2', 'hz_top', 'hz_bot']   # arms chosen directly by a probe (old qnorm / hazard)


def bounds(n):
    return [0] + [t for t in CHECKPOINTS if t < n] + [n]


def pack():
    d = run_path(RUN)
    d.mkdir(exist_ok=True)
    assert not (d / 'query-pack.json').exists(), 'pack is frozen'
    groups = sorted({s['group'] for s in get(run_path('loop-hazard-attr') / 'query-pack.json')['samples']})
    assert len(groups) == 11
    rng = np.random.default_rng(20261208)
    out, ctxs, originals = [], [], {}
    for g in groups:
        sd = run_path('loop-resample') / 'samples' / g
        prompt = get(sd / 'prompt.json')['prompt_token_ids']
        originals[g] = 48
        for j in sorted(rng.choice(48, size=PER_PREFIX, replace=False).tolist()):
            rec = get(sd / f's{j:03d}.json')
            c = rec['completion_token_ids'][:E]
            fin = rec['finish_reason'] if len(rec['completion_token_ids']) <= E else 'length'
            b = bounds(len(c))
            sid = f'{g}/s{j:03d}'
            out.append({'id': sid, 'group': g, 'kind': 'loop', 'j': j, 'finish_at_E': fin, 'prompt_ids': prompt, 'completion_ids': c,
                        'scopes': {f'{kind}_seg{k}': [[b[k], b[k + 1]]] for kind in ('pi', 'nll') for k in range(len(b) - 1)}})
            for t in b[1:-1]:
                ctxs.append({'id': f"{g}__s{j:03d}@{t}", 'sample': sid, 't': t, 'n': N_ROLL, 'seed_base': SEED_BASE + 1000 * len(ctxs)})
    put(d / 'query-pack.json', {'at': now(), 'definition': __doc__, 'source': 'runs/loop-resample/samples (label-blind uniform draw)',
                                'E': E, 'checkpoints': CHECKPOINTS, 'samples': out})
    put(d / 'rollout-plan.json', {'at': now(), 'checkpoints': CHECKPOINTS, 'n': N_ROLL, 'groups': groups,
                                  'sampling': {'temperature': 0.6, 'top_p': 0.95, 'top_k': 20, 'budget': E}, 'contexts': ctxs})
    print(len(out), 'trajectories,', len(ctxs), 'checkpoints,', N_ROLL * len(ctxs), 'rollouts at most')


def values():
    d = run_path(RUN)
    pk = get(d / 'query-pack.json')
    plan = get(d / 'rollout-plan.json')
    rel = get(d / 'relabel.json')                     # R at E for all 48 resamples of every prefix (written in the rollout job)
    out, missing = {}, []
    for s in pk['samples']:
        g, n = s['group'], len(s['completion_ids'])
        Rg = rel['groups'][g]
        R = Rg[s['j']]
        v0 = (sum(Rg) - R) / (len(Rg) - 1)
        b = bounds(n)
        Vs = {'all': [v0], 'h0': [v0], 'h1': [v0]}
        info = []
        for t in b[1:-1]:
            f = d / 'rollouts' / f"{g}__s{s['j']:03d}@{t}" / 'summary.json'
            if not f.exists():
                missing.append(f"{s['id']}@{t}")
                break
            sm = get(f)
            info.append(sm)
            if sm.get('saturated_from') is not None:
                for k in Vs:
                    Vs[k].append(sm['saturated_value'])
            else:
                r = sm['R']
                Vs['all'].append(float(np.mean(r)))
                Vs['h0'].append(float(np.mean(r[:len(r) // 2])))
                Vs['h1'].append(float(np.mean(r[len(r) // 2:])))
        if len(Vs['all']) != len(b) - 1:
            continue
        A = {k: [v[i + 1] - v[i] for i in range(len(v) - 1)] + [R - v[-1]] for k, v in ((k, v) for k, v in Vs.items())}
        base = {k: [R - v[i] for i in range(len(v))] for k, v in Vs.items()}   # U_k (R - V(t_k)): unbiased, noisier
        out[s['id']] = {'group': g, 'R': R, 'V0_loo': v0, 'bounds': b, 'V': Vs, 'A': A, 'A_R_minus_V': base, 'checkpoints': info}
    put(d / 'values.json', {'at': now(), 'missing': missing, 'samples': out})
    print('values for', len(out), 'of', len(pk['samples']), 'trajectories; missing', len(missing))


def midrank_spearman(x, y):
    def rk(v):
        v = np.asarray(v, float)
        o = np.argsort(v, kind='mergesort')
        r = np.empty(len(v))
        r[o] = np.arange(len(v))
        for u in np.unique(v):
            r[v == u] = r[v == u].mean()
        return r
    return float(np.corrcoef(rk(x), rk(y))[0, 1])


def evaluate():
    from loop_analysis import row_think_max
    from loop_sf_local import partial_spearman
    from loop_sf_query import row_tokens
    from loop_sft_eval import label
    d = run_path(RUN + '-32k')
    z = np.load(d / 'scores-b300.npz')
    assert (z['index_ids'] == np.arange(9437)).all()
    S = z['exact'].astype(np.float64)
    vj = get(run_path(RUN) / 'values.json')
    vals = vj['samples']
    assert not vj['missing'] and set(vals) == {s['id'] for s in get(run_path(RUN) / 'query-pack.json')['samples']}, 'incomplete cohort'
    row = {(str(a), str(b)): i for i, (a, b) in enumerate(zip(z['row_sample'], z['row_scope']))}

    def probe(kind, akey, half='all', parity=None):
        per = {}
        for sid, v in vals.items():
            if parity is not None and order[sid] % 2 != parity:
                continue
            w = v[akey][half]
            per[sid] = sum(w[k] * S[row[(sid, f'{kind}_seg{k}')]] for k in range(len(w)))
        groups = sorted({vals[s]['group'] for s in per})
        return np.mean([np.mean([per[s] for s in per if vals[s]['group'] == g], 0) for g in groups], 0)
    order = {}
    for sid in sorted(vals):
        order[sid] = sum(vals[x]['group'] == vals[sid]['group'] for x in order)
    probes = {'mcadv_pi': probe('pi', 'A'), 'mcadv_nll': probe('nll', 'A'), 'rbase_pi': probe('pi', 'A_R_minus_V'),
              'mcadv_pi_h0': probe('pi', 'A', 'h0'), 'mcadv_pi_h1': probe('pi', 'A', 'h1'),
              'mcadv_pi_even': probe('pi', 'A', parity=0), 'mcadv_pi_odd': probe('pi', 'A', parity=1),
              'hazard': np.load(run_path('loop-hazard-attr-32k') / 'contrast-hazard-exact.npy'),
              'sf_pq_full': np.load(run_path('loop-sf-query') / 'contrast-sf_pq_full.npy')}
    for k in ['mcadv_pi', 'mcadv_nll', 'rbase_pi']:
        np.save(d / f'contrast-{k}.npy', probes[k])
    tt = row_tokens()
    _, think_tot = row_think_max(9437, 'loop-train-labels-32k')
    conds = {}
    for f in ['loop-onestep', 'loop-onestep2', 'loop-hzstep']:
        conds |= get(run_path(f) / 'plan.json')['conditions']
    conds.pop('top_s2', None)

    def pred(x, rows):
        rows = np.asarray(rows)
        return float(len(rows) * (tt[rows] * x[rows]).sum() / tt[rows].sum())
    P = {k: {a: pred(x, conds[a]) for a in conds} for k, x in probes.items()}
    Lf = {a: pred(think_tot, conds[a]) / len(conds[a]) for a in conds}
    # per-context loop indicators of the 12 Adam arms (for midranks and the paired context bootstrap)
    plan = get(run_path('loop-sft-eval') / 'base' / 'resample-plan.json')
    held = [c for c in plan['contexts'] if c['split'] == 'heldout']
    roots = {a: r for r in ['loop-onestep-eval', 'loop-onestep2-eval', 'loop-hzstep-eval'] for a in conds if (run_path(r) / a / 'samples').exists()}
    assert len(roots) == 12, roots
    assert len({c['n'] for c in held}) == 1
    Y = {a: np.array([sum(label(get(run_path(roots[a]) / a / 'samples' / c['id'] / f's{j:03d}.json'))[0] == 'loop' for j in range(c['n']))
                      for c in held]) for a in conds}       # integer loop counts per context (equal n): ties stay exact
    arms = sorted(conds)
    counts = {a: float(Y[a].sum() / (held[0]['n'] * len(held))) for a in arms}          # held-out loop rate
    ref = get(run_path('loop-hzstep-eval') / 'result.json')['conditions']
    assert all(abs(counts[a] - ref[a]['heldout']['loop_rate']) < 1e-9 for a in arms), 'loop rates differ from loop-hzstep-eval'
    rng = np.random.default_rng(0)
    draws = rng.integers(0, len(held), (2000, len(held)))
    keep7 = [a for a in arms if a not in SELECTED]
    out = {'at': now(), 'definition': __doc__, 'pred': P, 'heldout_loop_rate': counts, 'tests': {}}
    for k in P:
        x = [P[k][a] for a in arms]
        r = {'rho12': midrank_spearman(x, [counts[a] for a in arms]),
             'rho7_unselected': midrank_spearman([P[k][a] for a in keep7], [counts[a] for a in keep7]),
             'partial12_given_length': partial_spearman(x, [counts[a] for a in arms], [Lf[a] for a in arms]),
             'random_lt_ctrl_a': bool(P[k]['random'] < P[k]['ctrl_a']),
             'rows_spearman_vs_hazard': midrank_spearman(probes[k], probes['hazard'])}
        out['tests'][k] = r
    # paired context bootstrap of rho differences (same draws for every probe)
    boot = {k: [] for k in P}
    for dr in draws:
        cnt = {a: int(Y[a][dr].sum()) for a in arms}
        for k in P:
            boot[k].append(midrank_spearman([P[k][a] for a in arms], [cnt[a] for a in arms]))
    for k in ['mcadv_pi', 'mcadv_nll', 'rbase_pi']:
        for ref in ['hazard', 'sf_pq_full']:
            dlt = np.array(boot[k]) - np.array(boot[ref])
            out['tests'][k][f'delta_rho12_vs_{ref}'] = {'mean': float(dlt.mean()), 'ci95': [float(np.quantile(dlt, .025)), float(np.quantile(dlt, .975))]}
    out['reliability'] = {f'{x}_{a}_vs_{b}': midrank_spearman(*(([P[f'mcadv_pi_{h}'][m] for m in arms] if x == 'arms' else probes[f'mcadv_pi_{h}']) for h in (a, b)))
                          for a, b in [('h0', 'h1'), ('even', 'odd')] for x in ('rows', 'arms')}
    t = out['tests']['mcadv_pi']
    out['decision'] = ('M1' if t['rho12'] >= 0.85 and t['rho7_unselected'] >= 0.70 and t['random_lt_ctrl_a'] else
                       'M2' if t['rho12'] >= 0.70 or t['rho7_unselected'] >= 0.70 else 'M3')
    put(d / 'result.json', out)
    lines = [f"loop-mcadv  {out['at']}  decision {out['decision']}  reliability {out['reliability']}"]
    for k, r in out['tests'].items():
        lines.append(f"  {k:<12} rho12 {r['rho12']:+.3f}  rho7 {r['rho7_unselected']:+.3f}  partial|len {r['partial12_given_length']:+.3f}  "
                     f"random<ctrl_a {r['random_lt_ctrl_a']}  rows~hazard {r['rows_spearman_vs_hazard']:+.3f}"
                     + ''.join(f"  d_vs_{ref} {r[f'delta_rho12_vs_{ref}']['mean']:+.3f} [{r[f'delta_rho12_vs_{ref}']['ci95'][0]:+.3f},{r[f'delta_rho12_vs_{ref}']['ci95'][1]:+.3f}]"
                               for ref in ['hazard', 'sf_pq_full'] if f'delta_rho12_vs_{ref}' in r))
    order = sorted(arms, key=lambda a: counts[a])
    lines.append('  P mcadv_pi ' + ', '.join(f"{a}:{P['mcadv_pi'][a]:+.4g}/{100 * counts[a]:.1f}%" for a in order))
    (d / 'result.txt').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    {'pack': pack, 'values': values, 'evaluate': evaluate}[sys.argv[1]]()
