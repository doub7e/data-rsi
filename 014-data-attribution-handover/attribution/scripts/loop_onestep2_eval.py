"""Score the second one-step test (runs/loop-onestep2): runaway-loop rate per arm, criteria frozen in
runs/loop-onestep2-eval/run.json.

    loop_onestep2_eval.py   -> runs/loop-onestep2-eval/result.json, result.txt

New arms (runs/loop-onestep2-eval/<arm>/samples): ctrl_c, ctrl_d, band2, ctrl_band2.  Reused (same contexts, seeds,
sampling, B300, image): top, top_s2, ctrl_a, ctrl_b, random, bottom, base_b300 from runs/loop-onestep-eval.
Labels: scripts/loop_sft_eval.py::label.  Paired 21-context bootstrap (10,000 draws, seed 0).
Primary: held-out top - mean(ctrl_a, ctrl_b, ctrl_c, ctrl_d) > 0 with the interval excluding 0, AND top above each of
the 4 controls.  Dose: band2 - ctrl_band2 > 0 (interval excluding 0) and smaller than top - mean(4 ctrl).
Secondary: spread of the 4 controls; the same primary without ctrl_d (less balanced: think_max SMD +0.20).
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import now, put, run_path  # noqa: E402
from loop_sft_eval import label  # noqa: E402

NEW = ['ctrl_c', 'ctrl_d', 'band2', 'ctrl_band2']
REUSED = ['top', 'top_s2', 'ctrl_a', 'ctrl_b', 'random', 'bottom', 'base_b300']
GROUPS = {'CTRL4': ['ctrl_a', 'ctrl_b', 'ctrl_c', 'ctrl_d'], 'CTRL3': ['ctrl_a', 'ctrl_b', 'ctrl_c']}
PAIRS = [('top', 'CTRL4'), ('top', 'CTRL3'), ('band2', 'ctrl_band2'), ('top', 'ctrl_a'), ('top', 'ctrl_b'), ('top', 'ctrl_c'),
         ('top', 'ctrl_d'), ('ctrl_c', 'ctrl_a'), ('ctrl_d', 'ctrl_a'), ('CTRL4', 'bottom'), ('top', 'band2'), ('band2', 'CTRL4'),
         ('ctrl_band2', 'random'), ('ctrl_c', 'base_b300'), ('ctrl_d', 'base_b300'), ('band2', 'base_b300'), ('ctrl_band2', 'base_b300')]


def main():
    new_root, old_root = run_path('loop-onestep2-eval'), run_path('loop-onestep-eval')
    plan = json.load(open(run_path('loop-sft-eval') / 'base' / 'resample-plan.json'))
    ctxs = plan['contexts']
    data = {}
    for c in NEW + REUSED:
        root = new_root if c in NEW else old_root
        p = json.load(open(root / c / 'resample-plan.json'))
        assert p['contexts'] == ctxs and p['sampling'] == plan['sampling'], c
        data[c] = {}
        for ctx in ctxs:
            rows = []
            for j in range(ctx['n']):
                rec = json.load(open(root / c / 'samples' / ctx['id'] / f's{j:03d}.json'))
                assert rec['seed'] == ctx['seed_base'] + j
                rows.append(label(rec))
            data[c][ctx['id']] = rows
    out = {'at': now(), 'definition': __doc__, 'conditions': {}, 'contrasts': {}, 'per_context': {}}
    rng = np.random.default_rng(0)
    for split in ['heldout', 'insample']:
        ids = [x['id'] for x in ctxs if x['split'] == split]
        L = {c: np.array([[l == 'loop' for l, _ in data[c][i]] for i in ids], float).mean(1) for c in data}
        A = {c: np.array([[l == 'act' for l, _ in data[c][i]] for i in ids], float).mean(1) for c in data}
        for g, members in GROUPS.items():
            L[g] = np.mean([L[m] for m in members], 0)
            A[g] = np.mean([A[m] for m in members], 0)
        boots = rng.integers(0, len(ids), size=(10000, len(ids)))
        for c in list(data) + list(GROUPS):
            bs = L[c][boots].mean(1)
            out['conditions'].setdefault(c, {})[split] = {
                'loop_rate': float(L[c].mean()), 'loop_ci95': [float(np.quantile(bs, .025)), float(np.quantile(bs, .975))],
                'act_rate': float(A[c].mean()), 'n_contexts': len(ids),
                'source': 'runs/loop-onestep2-eval' if c in NEW else ('runs/loop-onestep-eval' if c in REUSED else 'group')}
        for a, b in PAIRS:
            d = L[a] - L[b]
            bs = d[boots].mean(1)
            out['contrasts'].setdefault(f'{a}-{b}', {})[split] = {
                'diff': float(d.mean()), 'ci95': [float(np.quantile(bs, .025)), float(np.quantile(bs, .975))],
                'p_le_0': float((bs <= 0).mean()), 'contexts_up': int((d > 0).sum()), 'contexts_down': int((d < 0).sum())}
        for k, i in enumerate(ids):
            out['per_context'][i] = {c: float(L[c][k]) for c in list(data) + list(GROUPS)}
    H = {k: v['heldout'] for k, v in out['contrasts'].items()}
    C = {k: v['heldout']['loop_rate'] for k, v in out['conditions'].items()}
    prim = H['top-CTRL4']
    each = {c: C['top'] - C[c] for c in GROUPS['CTRL4']}
    dose = H['band2-ctrl_band2']
    out['primary'] = {'contrast': 'held-out top - mean(ctrl_a..ctrl_d)', **prim, 'top_minus_each_ctrl': each,
                      'passed': bool(prim['ci95'][0] > 0 and all(v > 0 for v in each.values()))}
    out['dose'] = {**dose, 'passed': bool(dose['ci95'][0] > 0 and dose['diff'] < prim['diff'])}
    ctrl = [C[c] for c in GROUPS['CTRL4']]
    out['control_spread'] = {'min': min(ctrl), 'max': max(ctrl), 'range': max(ctrl) - min(ctrl), 'top_minus_mean': prim['diff']}
    out['metrics'] = {f'{c}_heldout_loop_percent': round(100 * C[c], 2) for c in NEW + REUSED}
    out['metrics'].update({'primary_top_minus_ctrl4_pp': round(100 * prim['diff'], 2), 'primary_ci95_low_pp': round(100 * prim['ci95'][0], 2),
                           'primary_ci95_high_pp': round(100 * prim['ci95'][1], 2), 'primary_passed': int(out['primary']['passed']),
                           'dose_band2_minus_ctrl_pp': round(100 * dose['diff'], 2), 'dose_passed': int(out['dose']['passed']),
                           'control_range_pp': round(100 * out['control_spread']['range'], 2)})
    put(new_root / 'result.json', out)
    lines = []
    for split in ['heldout', 'insample']:
        lines.append(f'== {split}')
        for c in REUSED + NEW + list(GROUPS):
            r = out['conditions'][c][split]
            lines.append(f"  {c:<11} loop {r['loop_rate']:.3f} [{r['loop_ci95'][0]:.3f},{r['loop_ci95'][1]:.3f}]  act {r['act_rate']:.3f}")
        for k, v in out['contrasts'].items():
            x = v[split]
            lines.append(f"  {k:<20} {x['diff']:+.3f} [{x['ci95'][0]:+.3f},{x['ci95'][1]:+.3f}] P(<=0)={x['p_le_0']:.4f} ctx up/down {x['contexts_up']}/{x['contexts_down']}")
    lines.append(f"PRIMARY {json.dumps(out['primary'])}")
    lines.append(f"DOSE {json.dumps(out['dose'])}")
    lines.append(f"SPREAD {json.dumps(out['control_spread'])}")
    (new_root / 'result.txt').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
