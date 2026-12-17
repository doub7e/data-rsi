"""Score causal test 2 (runs/loop-sft-qnorm): runaway-loop rate per condition on the loop-sft-eval prefixes and seeds.

    loop_sft_qnorm_eval.py   -> runs/loop-sft-qnorm-eval/result.json, result.txt

Labels: scripts/loop_sft_eval.py::label (loop = cap reached and reasoning sentence-dup >= 0.3; act = stopped,
reasoning closed, parseable JSON).  New conditions are read from runs/loop-sft-qnorm-eval/<cond>/samples; base,
random and random_len are reused from runs/loop-sft-eval (identical contexts, seeds and sampling; reference only).
Pre-specified primary (runs/loop-sft-qnorm/run.json): held-out loop rate mean(top, top_s2) - mean(ctrl_a, ctrl_b)
> 0 with the paired context-bootstrap 95% interval excluding 0.  The bootstrap resamples contexts only; training
seed variability is shown by top-top_s2 and ctrl_a-ctrl_a_s2, control-draw variability by ctrl_a_s2-ctrl_b
(both seed 43).  CTRL3 = mean of the three control trainings (secondary).
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import now, put, run_path  # noqa: E402
from loop_sft_eval import label  # noqa: E402

NEW = ['top', 'top_s2', 'ctrl_a', 'ctrl_a_s2', 'ctrl_b']
REUSED = ['base', 'random', 'random_len']
GROUPS = {'TOP': ['top', 'top_s2'], 'CTRL': ['ctrl_a', 'ctrl_b'], 'CTRL3': ['ctrl_a', 'ctrl_a_s2', 'ctrl_b']}
PAIRS = [('TOP', 'CTRL'), ('top', 'ctrl_a'), ('top_s2', 'ctrl_b'), ('top_s2', 'ctrl_a_s2'), ('TOP', 'CTRL3'),
         ('top', 'top_s2'), ('ctrl_a', 'ctrl_a_s2'), ('ctrl_a_s2', 'ctrl_b'), ('TOP', 'base'), ('CTRL', 'base')]


def main():
    new_root, old_root = run_path('loop-sft-qnorm-eval'), run_path('loop-sft-eval')
    plan = json.load(open(old_root / 'base' / 'resample-plan.json'))
    ctxs = plan['contexts']
    for c in NEW:
        p = json.load(open(new_root / c / 'resample-plan.json'))
        assert p['contexts'] == ctxs and p['sampling'] == plan['sampling'], c
    data = {}
    for c in NEW + REUSED:
        root = new_root if c in NEW else old_root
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
        T = {c: np.array([[n for _, n in data[c][i]] for i in ids], float).mean(1) for c in data}
        for g, members in GROUPS.items():
            L[g] = np.mean([L[m] for m in members], 0)
            A[g] = np.mean([A[m] for m in members], 0)
            T[g] = np.mean([T[m] for m in members], 0)
        boots = rng.integers(0, len(ids), size=(10000, len(ids)))
        for c in list(data) + list(GROUPS):
            bs = L[c][boots].mean(1)
            out['conditions'].setdefault(c, {})[split] = {
                'loop_rate': float(L[c].mean()), 'loop_ci95': [float(np.quantile(bs, .025)), float(np.quantile(bs, .975))],
                'act_rate': float(A[c].mean()), 'mean_completion_tokens': float(T[c].mean()), 'n_contexts': len(ids),
                'source': 'runs/loop-sft-eval' if c in REUSED else 'runs/loop-sft-qnorm-eval'}
        for a, b in PAIRS:
            d = L[a] - L[b]
            bs = d[boots].mean(1)
            out['contrasts'].setdefault(f'{a}-{b}', {})[split] = {
                'diff': float(d.mean()), 'ci95': [float(np.quantile(bs, .025)), float(np.quantile(bs, .975))],
                'p_le_0': float((bs <= 0).mean()), 'contexts_up': int((d > 0).sum()), 'contexts_down': int((d < 0).sum()),
                'act_diff': float((A[a] - A[b]).mean()), 'tokens_diff': float((T[a] - T[b]).mean())}
        for k, i in enumerate(ids):
            out['per_context'][i] = {c: float(L[c][k]) for c in list(data) + list(GROUPS)}
    prim = out['contrasts']['TOP-CTRL']['heldout']
    out['primary'] = {'contrast': 'held-out mean(top, top_s2) - mean(ctrl_a, ctrl_b)', **prim,
                      'passed': bool(prim['diff'] > 0 and prim['ci95'][0] > 0),
                      'replicate_spread': {k: out['contrasts'][k]['heldout']['diff'] for k in ('top-top_s2', 'ctrl_a-ctrl_a_s2', 'ctrl_a_s2-ctrl_b')}}
    C = out['conditions']
    out['metrics'] = {f'{c}_heldout_loop_percent': 100 * C[c]['heldout']['loop_rate'] for c in NEW + ['base']}
    out['metrics'].update({f'{c}_heldout_act_percent': 100 * C[c]['heldout']['act_rate'] for c in NEW})
    out['metrics'].update({'primary_top_minus_ctrl_pp': 100 * prim['diff'], 'primary_ci95_low_pp': 100 * prim['ci95'][0],
                           'primary_ci95_high_pp': 100 * prim['ci95'][1], 'primary_passed': int(out['primary']['passed'])})
    put(run_path('loop-sft-qnorm-eval') / 'result.json', out)
    lines = []
    for split in ['heldout', 'insample']:
        lines.append(f'== {split}')
        for c in NEW + list(GROUPS) + REUSED:
            r = C[c][split]
            lines.append(f"  {c:<11} loop {r['loop_rate']:.3f} [{r['loop_ci95'][0]:.3f},{r['loop_ci95'][1]:.3f}]  act {r['act_rate']:.3f}  tokens {r['mean_completion_tokens']:.0f}")
        for k, v in out['contrasts'].items():
            x = v[split]
            lines.append(f"  {k:<16} {x['diff']:+.3f} [{x['ci95'][0]:+.3f},{x['ci95'][1]:+.3f}] P(<=0)={x['p_le_0']:.4f} ctx up/down {x['contexts_up']}/{x['contexts_down']}  act {x['act_diff']:+.3f}  tokens {x['tokens_diff']:+.0f}")
    lines.append(f"PRIMARY {json.dumps(out['primary'])}")
    (run_path('loop-sft-qnorm-eval') / 'result.txt').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
