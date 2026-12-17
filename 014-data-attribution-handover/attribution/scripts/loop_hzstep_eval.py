"""Score the one-step causal test of the close-hazard ranking (runs/loop-hzstep); criteria frozen in
runs/loop-hzstep-eval/run.json.

    loop_hzstep_eval.py   -> runs/loop-hzstep-eval/result.json, result.txt

New arms (runs/loop-hzstep-eval/<arm>/samples): hz_top, hz_ctrl, hz_bot.  Reused (same contexts, seeds, sampling, B300,
image): runs/loop-onestep-eval (top, ctrl_a, ctrl_b, random, bottom, base_b300) and runs/loop-onestep2-eval (ctrl_c,
ctrl_d, band2, ctrl_band2) when present.  Labels: scripts/loop_sft_eval.py::label.  Paired 21-context bootstrap
(10,000 draws, seed 0).
Primary: held-out hz_top - hz_ctrl > 0 AND hz_ctrl - hz_bot > 0, each interval excluding 0 (C1 both, C2 one, C3 none).
Secondary: sizes vs the old ranking's gaps; Spearman(P_arm, loop rate) over all distinct-row one-step arms for the
hazard and the old query (P_arm as scripts/hazard_attr_analysis.py).
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import get, now, put, run_path  # noqa: E402
from contrast_analysis import spearman  # noqa: E402
from loop_sft_eval import label  # noqa: E402

NEW = ['hz_top', 'hz_ctrl', 'hz_bot']
OLD1 = ['top', 'ctrl_a', 'ctrl_b', 'random', 'bottom', 'base_b300']
OLD2 = ['ctrl_c', 'ctrl_d', 'band2', 'ctrl_band2']
PAIRS = [('hz_top', 'hz_ctrl'), ('hz_ctrl', 'hz_bot'), ('hz_top', 'hz_bot'), ('top', 'CTRL'), ('CTRL', 'bottom'),
         ('hz_bot', 'bottom'), ('hz_top', 'top'), ('hz_ctrl', 'CTRL'), ('hz_top', 'base_b300'), ('hz_ctrl', 'base_b300'),
         ('hz_bot', 'base_b300')]


def main():
    plan = get(run_path('loop-sft-eval') / 'base' / 'resample-plan.json')
    ctxs = plan['contexts']
    roots = {c: run_path('loop-hzstep-eval') for c in NEW} | {c: run_path('loop-onestep-eval') for c in OLD1}
    if (run_path('loop-onestep2-eval') / 'result.json').exists():
        roots |= {c: run_path('loop-onestep2-eval') for c in OLD2}
    data = {}
    for c, root in roots.items():
        p = get(root / c / 'resample-plan.json')
        assert p['contexts'] == ctxs and p['sampling'] == plan['sampling'], c
        data[c] = {}
        for ctx in ctxs:
            rows = []
            for j in range(ctx['n']):
                rec = get(root / c / 'samples' / ctx['id'] / f's{j:03d}.json')
                assert rec['seed'] == ctx['seed_base'] + j
                rows.append(label(rec))
            data[c][ctx['id']] = rows
    ctrl = [c for c in ['ctrl_a', 'ctrl_b', 'ctrl_c', 'ctrl_d'] if c in data]
    out = {'at': now(), 'definition': __doc__, 'arms': sorted(data), 'ctrl_group': ctrl, 'conditions': {}, 'contrasts': {}}
    rng = np.random.default_rng(0)
    for split in ['heldout', 'insample']:
        ids = [x['id'] for x in ctxs if x['split'] == split]
        L = {c: np.array([[l == 'loop' for l, _ in data[c][i]] for i in ids], float).mean(1) for c in data}
        L['CTRL'] = np.mean([L[c] for c in ctrl], 0)
        boots = rng.integers(0, len(ids), size=(10000, len(ids)))
        for c in L:
            bs = L[c][boots].mean(1)
            out['conditions'].setdefault(c, {})[split] = {'loop_rate': float(L[c].mean()), 'loop_ci95': [float(np.quantile(bs, .025)), float(np.quantile(bs, .975))],
                                                          'n_contexts': len(ids)}
        for a, b in PAIRS:
            d = L[a] - L[b]
            bs = d[boots].mean(1)
            out['contrasts'].setdefault(f'{a}-{b}', {})[split] = {
                'diff': float(d.mean()), 'ci95': [float(np.quantile(bs, .025)), float(np.quantile(bs, .975))],
                'p_le_0': float((bs <= 0).mean()), 'contexts_up': int((d > 0).sum()), 'contexts_down': int((d < 0).sum())}
    H = {k: v['heldout'] for k, v in out['contrasts'].items()}
    up, down = H['hz_top-hz_ctrl'], H['hz_ctrl-hz_bot']
    a_ok, b_ok = up['ci95'][0] > 0, down['ci95'][0] > 0
    out['primary'] = {'hz_top_minus_hz_ctrl': up, 'hz_ctrl_minus_hz_bot': down, 'upper_half_met': bool(a_ok), 'lower_half_met': bool(b_ok),
                      'decision': 'C1' if a_ok and b_ok else ('C2' if a_ok or b_ok else 'C3')}
    # secondary: local test over all distinct-row one-step arms
    from loop_sf_query import row_tokens
    tt = row_tokens()
    conds = {}
    for f in ['loop-onestep', 'loop-onestep2', 'loop-hzstep']:
        conds |= get(run_path(f) / 'plan.json')['conditions']
    conds.pop('top_s2', None)
    hz = np.load(run_path('loop-hazard-attr-32k') / 'contrast-hazard-exact.npy')
    old = np.load(run_path('loop-attr-32k') / 'contrast-b300-loop-qnorm-full.npy')
    arms = [c for c in conds if c in data]
    rate = {c: out['conditions'][c]['heldout']['loop_rate'] for c in arms}

    def pred(c, rows):
        rows = np.asarray(rows)
        return float(len(rows) * (tt[rows] * c[rows]).sum() / tt[rows].sum())
    out['local_test'] = {}
    for name, c in [('hazard', hz), ('old_qnorm', old)]:
        P = {a: pred(c, conds[a]) for a in arms}
        out['local_test'][name] = {'pred': P, 'spearman_vs_loop_rate': spearman(np.array([P[a] for a in arms]), np.array([rate[a] for a in arms])),
                                   'n_arms': len(arms), 'arms': arms}
    C = {k: v['heldout']['loop_rate'] for k, v in out['conditions'].items()}
    out['metrics'] = {f'{c}_heldout_loop_percent': round(100 * C[c], 2) for c in NEW}
    out['metrics'].update({'hz_top_minus_hz_ctrl_pp': round(100 * up['diff'], 2), 'hz_top_minus_hz_ctrl_ci_low_pp': round(100 * up['ci95'][0], 2),
                           'hz_ctrl_minus_hz_bot_pp': round(100 * down['diff'], 2), 'hz_ctrl_minus_hz_bot_ci_low_pp': round(100 * down['ci95'][0], 2),
                           'old_top_minus_ctrl_pp': round(100 * H['top-CTRL']['diff'], 2), 'old_ctrl_minus_bottom_pp': round(100 * H['CTRL-bottom']['diff'], 2),
                           'local_rho_hazard': round(out['local_test']['hazard']['spearman_vs_loop_rate'], 3),
                           'local_rho_old_qnorm': round(out['local_test']['old_qnorm']['spearman_vs_loop_rate'], 3),
                           'n_arms_local': len(arms), 'decision_C': {'C1': 1, 'C2': 2, 'C3': 3}[out['primary']['decision']]})
    put(run_path('loop-hzstep-eval') / 'result.json', out)
    lines = []
    for split in ['heldout', 'insample']:
        lines.append(f'== {split}')
        for c in NEW + [x for x in OLD1 + OLD2 if x in data] + ['CTRL']:
            r = out['conditions'][c][split]
            lines.append(f"  {c:<11} loop {r['loop_rate']:.3f} [{r['loop_ci95'][0]:.3f},{r['loop_ci95'][1]:.3f}]")
        for k, v in out['contrasts'].items():
            x = v[split]
            lines.append(f"  {k:<20} {x['diff']:+.3f} [{x['ci95'][0]:+.3f},{x['ci95'][1]:+.3f}] P(<=0)={x['p_le_0']:.4f} ctx up/down {x['contexts_up']}/{x['contexts_down']}")
    for name, t in out['local_test'].items():
        lines.append(f"LOCAL {name:<10} rho {t['spearman_vs_loop_rate']:+.3f} over {t['n_arms']} arms: " +
                     ', '.join(f"{a}:{t['pred'][a]:+.4g}/{100 * rate[a]:.1f}%" for a in arms))
    lines.append(f"PRIMARY {out['primary']['decision']} upper {out['primary']['upper_half_met']} lower {out['primary']['lower_half_met']}")
    (run_path('loop-hzstep-eval') / 'result.txt').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
