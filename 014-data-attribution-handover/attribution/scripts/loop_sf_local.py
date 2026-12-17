"""Local causal test of the general turn-level probe (criteria frozen in runs/loop-sf-local/run.json).

    loop_sf_local.py   (CPU, light)  -> runs/loop-sf-local/{result.json, result.txt}

Scores the frozen score-function contrasts of runs/loop-sf-query (sequence-sum log p, per-prefix L(1-L) weights) and the
references (old token-mean contrasts, hand-built close-hazard query, trivial length features) on the one-step arms:
P_arm = 128 * sum_i n_i c_i / sum_i n_i over the arm rows (n_i = trained target tokens), Spearman with the held-out
loop rate of the 12 distinct-row Adam arms, the 9 SGD arms, and -dH4 of the 9 LF one-step checkpoints.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import get, now, put, run_path  # noqa: E402
from contrast_analysis import spearman  # noqa: E402
from loop_analysis import row_think_max  # noqa: E402
from loop_sf_query import row_tokens  # noqa: E402

RUN = 'loop-sf-local'
SELECTED_BY = {'hazard': ['hz_top', 'hz_bot'], 'old_qnorm': ['top', 'bottom', 'band2'], 'old_mean': ['top', 'bottom', 'band2']}


def ranks(x):
    x = np.asarray(x, float)
    o = np.argsort(x, kind='mergesort')
    r = np.empty(len(x))
    r[o] = np.arange(len(x))
    for v in np.unique(x):  # midranks for ties
        m = x == v
        r[m] = r[m].mean()
    return r


def partial_spearman(x, y, z):
    """Spearman of x and y controlling for z (Pearson of ranks, first-order partial)."""
    rx, ry, rz = ranks(x), ranks(y), ranks(z)
    c = np.corrcoef([rx, ry, rz])
    rxy, rxz, ryz = c[0, 1], c[0, 2], c[1, 2]
    den = np.sqrt((1 - rxz ** 2) * (1 - ryz ** 2))
    return float((rxy - rxz * ryz) / den) if den > 0 else float('nan')


def main():
    d = run_path(RUN)
    tt = row_tokens()
    _, think_tot = row_think_max(9437, 'loop-train-labels-32k')
    probes = {
        'sf_pq_full': np.load(run_path('loop-sf-query') / 'contrast-sf_pq_full.npy'),
        'sf_eq_full': np.load(run_path('loop-sf-query') / 'contrast-sf_eq_full.npy'),
        'sf_pq_think': np.load(run_path('loop-sf-query') / 'contrast-sf_pq_think.npy'),
        'sf_pq_full_relatif': np.load(run_path('loop-sf-query') / 'contrast-sf_pq_full_relatif.npy'),
        'old_qnorm': np.load(run_path('loop-attr-32k') / 'contrast-b300-loop-qnorm-full.npy'),
        'old_mean': np.load(run_path('loop-attr-32k') / 'contrast-b300-loop-full.npy'),
        'hazard': np.load(run_path('loop-hazard-attr-32k') / 'contrast-hazard-exact.npy'),
    }
    for c in probes.values():
        assert c.shape == (9437,)
    conds = {}
    for f in ['loop-onestep', 'loop-onestep2', 'loop-hzstep']:
        conds |= get(run_path(f) / 'plan.json')['conditions']
    conds.pop('top_s2', None)

    def pred(c, rows):
        rows = np.asarray(rows)
        return float(len(rows) * (tt[rows] * c[rows]).sum() / tt[rows].sum())

    def feat(f, rows):
        rows = np.asarray(rows)
        return float((tt[rows] * f[rows]).sum() / tt[rows].sum())

    hz = get(run_path('loop-hzstep-eval') / 'result.json')['conditions']
    sg = get(run_path('sgd-adam-step-eval') / 'result.json')['conditions']
    ph1 = get(run_path('sgd-adam-step') / 'result.json')['table']
    bench = {'adam_12': {a: hz[a]['heldout']['loop_rate'] for a in conds if a in hz},
             'sgd_9': {k.split(':')[1]: v['heldout_loop_rate'] for k, v in sg.items() if k.startswith('S:')},
             'dH4_9': {a: -t['dH4_A_LF'] for a, t in ph1.items()}}
    assert len(bench['adam_12']) == 12 and len(bench['sgd_9']) == 9 and len(bench['dH4_9']) == 9, {k: len(v) for k, v in bench.items()}
    P = {name: {a: pred(c, conds[a]) for a in conds} for name, c in probes.items()}
    P['len_think_total'] = {a: feat(think_tot, conds[a]) for a in conds}
    P['len_target_tokens'] = {a: feat(tt, conds[a]) for a in conds}
    out = {'at': now(), 'definition': __doc__, 'arms': {k: sorted(v) for k, v in bench.items()}, 'pred': P, 'benchmarks': bench, 'tests': {}}
    for name in P:
        r = {}
        for b, rate in bench.items():
            arms = sorted(rate)
            x, y = [P[name][a] for a in arms], [rate[a] for a in arms]
            z = [P['len_think_total'][a] for a in arms]
            r[b] = {'spearman': spearman(np.array(x), np.array(y)), 'partial_given_think_total': partial_spearman(x, y, z), 'n': len(arms)}
            keep = [a for a in arms if a not in SELECTED_BY.get(name, [])]
            if len(keep) < len(arms):
                r[b]['spearman_excl_selected'] = spearman(np.array([P[name][a] for a in keep]), np.array([rate[a] for a in keep]))
                r[b]['n_excl_selected'] = len(keep)
        r['length_order_random_lt_ctrl_a'] = bool(P[name]['random'] < P[name]['ctrl_a'])
        out['tests'][name] = r
    t = out['tests']['sf_pq_full']
    rho = t['adam_12']['spearman']
    out['decision'] = ('T1' if rho >= 0.85 and t['length_order_random_lt_ctrl_a'] else 'T2' if rho >= 0.70 else 'T3')
    put(d / 'result.json', out)
    lines = [f"loop-sf-local  {out['at']}  decision {out['decision']} (primary sf_pq_full rho12 {rho:+.3f}, length order {t['length_order_random_lt_ctrl_a']})"]
    for name, r in out['tests'].items():
        lines.append(f"  {name:<19} " + '  '.join(
            f"{b}: rho {x['spearman']:+.3f} partial|len {x['partial_given_think_total']:+.3f}" + (f" excl-sel {x['spearman_excl_selected']:+.3f}(n={x['n_excl_selected']})" if 'spearman_excl_selected' in x else '')
            for b, x in r.items() if isinstance(x, dict)) + f"  random<ctrl_a {r['length_order_random_lt_ctrl_a']}")
    arms = sorted(bench['adam_12'], key=lambda a: bench['adam_12'][a])
    lines.append('arms by Adam loop rate: ' + ', '.join(f"{a} {100 * bench['adam_12'][a]:.1f}%" for a in arms))
    for name in ['sf_pq_full', 'old_qnorm', 'hazard', 'len_think_total']:
        lines.append(f"  P {name:<16} " + ', '.join(f"{a}:{P[name][a]:+.4g}" for a in arms))
    (d / 'result.txt').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
