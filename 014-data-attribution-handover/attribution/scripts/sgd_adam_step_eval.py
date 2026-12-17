"""Score the loop-rate evaluation of one-step SGD (runs/sgd-adam-step-eval); criteria frozen in its run.json.

    sgd_adam_step_eval.py   -> runs/sgd-adam-step-eval/result.json, result.txt

SGD arms: runs/sgd-adam-step-eval/<arm>/samples (S_round(eta*), scripts/run_sgd_eval.sh).  Adam arms (the evaluated
LLaMA-Factory checkpoints, same contexts / seeds / sampling / image / B300): runs/loop-onestep-eval (top, ctrl_a, random,
bottom, base_b300), runs/loop-onestep2-eval (band2, ctrl_band2), runs/loop-hzstep-eval (hz_top, hz_ctrl, hz_bot).
Labels scripts/loop_sft_eval.py::label.  Paired 21-context bootstrap (10,000 draws, seed 0), the same draws for every
contrast.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import get, now, put, run_path  # noqa: E402
from contrast_analysis import spearman  # noqa: E402
from loop_sft_eval import label  # noqa: E402

RUN = 'sgd-adam-step-eval'
ARMS = ['random', 'ctrl_a', 'ctrl_band2', 'top', 'bottom', 'band2', 'hz_top', 'hz_ctrl', 'hz_bot']
ADAM_ROOT = {'top': 'loop-onestep-eval', 'ctrl_a': 'loop-onestep-eval', 'random': 'loop-onestep-eval', 'bottom': 'loop-onestep-eval',
             'base_b300': 'loop-onestep-eval', 'band2': 'loop-onestep2-eval', 'ctrl_band2': 'loop-onestep2-eval',
             'hz_top': 'loop-hzstep-eval', 'hz_ctrl': 'loop-hzstep-eval', 'hz_bot': 'loop-hzstep-eval'}
PAIRS = [('ctrl_a', 'random'), ('ctrl_a', 'ctrl_band2'), ('hz_top', 'hz_ctrl'), ('hz_ctrl', 'hz_bot'), ('top', 'ctrl_a')]


def main():
    plan = get(run_path('loop-sft-eval') / 'base' / 'resample-plan.json')
    ctxs = plan['contexts']
    roots = {('S', a): run_path(RUN) for a in ARMS if (run_path(RUN) / a / 'progress.json').exists()}
    roots |= {('A', a): run_path(r) for a, r in ADAM_ROOT.items()}
    data, missing = {}, {}
    for (opt, a), root in roots.items():
        p = get(root / a / 'resample-plan.json')
        assert p['contexts'] == ctxs and p['sampling'] == plan['sampling'], (opt, a)
        rows = {}
        for ctx in ctxs:
            out = []
            for j in range(ctx['n']):
                f = root / a / 'samples' / ctx['id'] / f's{j:03d}.json'
                if not f.exists():
                    missing.setdefault(f'{opt}:{a}', 0)
                    missing[f'{opt}:{a}'] += 1
                    continue
                rec = get(f)
                assert rec['seed'] == ctx['seed_base'] + j
                out.append(label(rec)[0] == 'loop')
            rows[ctx['id']] = out
        data[(opt, a)] = rows
    held = [x['id'] for x in ctxs if x['split'] == 'heldout']
    ins = [x['id'] for x in ctxs if x['split'] == 'insample']
    L = {k: np.array([np.mean(v[c]) for c in held]) for k, v in data.items()}
    Li = {k: float(np.mean([np.mean(v[c]) for c in ins])) for k, v in data.items()}
    rng = np.random.default_rng(0)
    draws = rng.integers(0, len(held), (10000, len(held)))

    def bt(d):
        b = d[draws].mean(1)
        return {'diff': float(d.mean()), 'ci95': [float(np.quantile(b, .025)), float(np.quantile(b, .975))],
                'p_le_0': float((b <= 0).mean()), 'contexts_up': int((d > 0).sum()), 'contexts_down': int((d < 0).sum())}
    out = {'at': now(), 'definition': __doc__, 'missing_samples': missing,
           'conditions': {f'{o}:{a}': {'heldout_loop_rate': float(L[(o, a)].mean()), 'heldout_ci95': bt(L[(o, a)])['ci95'],
                                       'insample_loop_rate': Li[(o, a)], 'n_samples': sum(len(x) for x in data[(o, a)].values())}
                          for (o, a) in data}}
    con = {}
    for x, y in PAIRS:
        r = {}
        for o in ['A', 'S']:
            if (o, x) in L and (o, y) in L:
                r[o] = bt(L[(o, x)] - L[(o, y)])
        if 'A' in r and 'S' in r:
            r['A-S'] = bt((L[('A', x)] - L[('A', y)]) - (L[('S', x)] - L[('S', y)]))
        con[f'{x}-{y}'] = r
    out['contrasts'] = con
    p = con.get('ctrl_a-random', {})
    if 'S' in p and 'A-S' in p:
        cS, cA, dAS = p['S'], p['A'], p['A-S']
        band = 0.25 * abs(cA['diff'])
        lab = ('reversed' if cS['ci95'][1] < 0 else
               'absent' if (cS['ci95'][0] >= -band and cS['ci95'][1] <= band) else
               'reduced' if (cS['ci95'][0] > 0 and dAS['ci95'][0] > 0) else
               'persists' if (cS['ci95'][0] > 0 and dAS['ci95'][0] <= 0 <= dAS['ci95'][1]) else 'undetermined')
        out['primary'] = {'C_adam': cA, 'C_sgd': cS, 'C_adam_minus_sgd': dAS, 'equivalence_band': band, 'label': lab,
                          'scope': 'fixed data groups ctrl_a vs random'}
    # secondary: Spearman over arms
    s_arms = [a for a in ARMS if ('S', a) in L]
    if len(s_arms) >= 4:
        loc = get(run_path('loop-hzstep-eval') / 'result.json')['local_test']
        ls = [float(L[('S', a)].mean()) for a in s_arms]
        sec = {'arms': s_arms,
               'vs_P_hazard': spearman(ls, [loc['hazard']['pred'][a] for a in s_arms]),
               'vs_P_old': spearman(ls, [loc['old_qnorm']['pred'][a] for a in s_arms]),
               'vs_adam_loop_rate': spearman(ls, [float(L[('A', a)].mean()) for a in s_arms])}
        ph1 = run_path('sgd-adam-step') / 'result.json'
        if ph1.exists():
            r1 = get(ph1)
            k = f"dH4_S_round"
            sec['vs_minus_dH4_S_round_eta_star'] = spearman(ls, [-r1['table'][a][k] for a in s_arms])
            sec['eta_star_round'] = r1['eta_star']['round']['eta_star']
        out['secondary_spearman'] = sec
    put(run_path(RUN) / 'result.json', out)
    lines = [f"sgd-adam-step-eval  {out['at']}  missing={missing}"]
    for k, v in sorted(out['conditions'].items(), key=lambda kv: -kv[1]['heldout_loop_rate']):
        lines.append(f"  {k:14s} held-out {v['heldout_loop_rate']:.3f} [{v['heldout_ci95'][0]:.3f},{v['heldout_ci95'][1]:.3f}]  in-sample {v['insample_loop_rate']:.3f}  n={v['n_samples']}")
    for c, r in con.items():
        lines.append(f"  {c}: " + '; '.join(f"{o} {x['diff']:+.3f} [{x['ci95'][0]:+.3f},{x['ci95'][1]:+.3f}]" for o, x in r.items()))
    if 'primary' in out:
        lines.append(f"PRIMARY {out['primary']['label']} (band {out['primary']['equivalence_band']:.3f})")
    if 'secondary_spearman' in out:
        lines.append('SECONDARY ' + str(out['secondary_spearman']))
    (run_path(RUN) / 'result.txt').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
