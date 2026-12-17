"""One-step causal test of the key-turn contrast queries of runs/keyturn-probe (runs/keyturn-arms, -eval).

    keyturn_arms.py plan       (CPU, numpy) -> runs/keyturn-arms/plan.json, runs/keyturn-arms-eval/evaluation-plan.json
    LOOP_SFT_RUN=keyturn-arms scripts/run_loop_sft_data.sh   (CPU job, sft image) -> data/<arm>/train.jsonl, configs
    scripts/run_keyturn_arm.sh <arm>     (2 GPUs, sft image) -> runs/keyturn-arms/ckpt/<arm>
    MODEL_DIR=... scripts/run_keyturn_eval.sh <arm>   (1 GPU, vllm image) -> runs/keyturn-arms-eval/<arm>/labels.json
    keyturn_arms.py analyze    (CPU, numpy) -> runs/keyturn-arms-eval/result.json, result.txt

Arms (128 rows each, recipe of runs/loop-hzstep: one fresh AdamW step, lr 2e-5, the 128 rows as one global batch,
seed 42): for every task t whose primary context passed the keyturn-probe gate, top_<t> = the 128 rows with the largest
primary contrast c_t (pi_turn; upweighting predicted to raise the pass rate of the key turn) and bot_<t> = the 128 most
negative; rand = 128 random rows (rng 7) outside every selected set.  Every arm resamples every gated context
(96 samples, the same seeds for every arm) and is labelled with the frozen rubrics.
Primary (per task t): pass rate among rubric-scorable samples, top_t - bot_t on context t, 95% paired bootstrap CI
(2,000 draws of the 96 sample indices j, shared by both arms because sample j uses the same seed in every arm; each
draw recomputes both scorable pass rates); success if the lower bound > 0.  Also reported: pass / all 96 (None counted
as not passing), so that an arm cannot raise the conditional rate by turning failures into truncations.  Secondary:
top_t - rand, rand - bot_t; specificity = the own-task difference minus the mean difference of the same two arms on the
other gated contexts; scorable rates.
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PROBE = ROOT / 'runs/keyturn-probe'
ARMS = ROOT / 'runs/keyturn-arms'
EVAL = ROOT / 'runs/keyturn-arms-eval'
K = 128
N_EVAL = 96


def get(p):
    return json.loads(Path(p).read_text())


def put(p, d):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(d, ensure_ascii=False, indent=2) + '\n')


def plan(*ctxs):
    """ctxs: the gated contexts (from runs/keyturn-probe/result.json, decided before this call)."""
    assert ctxs, 'pass the gated contexts explicitly'
    res = get(PROBE / 'result.json')
    for c in ctxs:
        assert c in res['eligible'], c
    _write_plan(ctxs, {c: f'runs/keyturn-probe/contrast-{c}-pi_turn.npy' for c in ctxs}, {'exploratory': False})


def plan_hint(*ctxs):
    """Exploratory arms of runs/keyturn-hint/amendment-4.json: per context Query_HH where min(hint_pass, hint_fail) >= 8,
    else Query_H; gate pi_turn reliability (Pearson SB) >= 0.5 and above the max of its permutation null."""
    assert ctxs, 'pass the gated contexts explicitly'
    res = get(ROOT / 'runs/keyturn-hint/result.json')['contexts']
    src, why = {}, {}
    for c in ctxs:
        r = res[c]['pi_turn']
        q = 'HH' if min(r['n']['hint_pass'], r['n']['hint_fail']) >= 8 else 'H'
        assert q in r, (c, q)
        assert r[q]['sb'] >= 0.5 and r[q]['sb'] > r[q]['null_sb_max'], (c, q, r[q])
        src[c] = f'runs/keyturn-hint/contrast-{c}-{q}-pi_turn.npy'
        why[c] = {'query': q, 'reliability_sb': r[q]['sb'], 'null_sb_max': r[q]['null_sb_max'], 'n': r['n']}
    _write_plan(ctxs, src, {'exploratory': True, 'gate': 'runs/keyturn-hint/amendment-4.json', 'gate_values': why})


def _write_plan(ctxs, src, extra):
    assert not (ARMS / 'plan.json').exists(), 'plan is frozen'
    conds = {}
    for c in ctxs:
        v = np.load(ROOT / src[c]).astype(np.float64)
        o = np.argsort(-v, kind='stable')
        t = c.replace('-', '_')
        conds[f'top_{t}'] = [int(x) for x in o[:K]]
        conds[f'bot_{t}'] = [int(x) for x in o[-K:]]
    used = set(x for v in conds.values() for x in v)
    pool = np.array([r for r in range(9437) if r not in used])
    conds['rand'] = [int(x) for x in np.sort(np.random.default_rng(7).choice(pool, K, replace=False))]
    overlap = {a: {b: len(set(conds[a]) & set(conds[b])) for b in conds if b != a} for a in conds}
    put(ARMS / 'plan.json', {'definition': __doc__, 'gated_contexts': list(ctxs), 'sources': src, 'K': K,
                             'conditions': conds, 'seeds': {k: 42 for k in conds}, 'overlap': overlap,
                             'recipe': 'identical to runs/loop-hzstep (one AdamW step, lr 2e-5, 128 rows as one global batch)',
                             **extra})
    rp = get(PROBE / 'resample-plan.json')
    rub = {t['ctx']: t['rubric'] for t in get(PROBE / 'keyturn-plan.json')['tasks']}
    ectx = [{'id': c['id'], 'rubric': rub[c['id']], 'source_call': c['source_call'], 'n': N_EVAL,
             'seed_base': 3700000000 + 1000 * i} for i, c in enumerate(rp['contexts']) if c['id'] in ctxs]
    put(EVAL / 'evaluation-plan.json', {'sampling': rp['sampling'], 'contexts': ectx, 'arms': list(conds) + ['base']})
    print(json.dumps({k: len(v) for k, v in conds.items()}), json.dumps(overlap))


def rate(rows):
    y = np.array([r['label'] for r in rows if r['label'] is not None], dtype=float)
    return y


def analyze():
    plan = get(ARMS / 'plan.json')
    ev = get(EVAL / 'evaluation-plan.json')
    arms = [a for a in ev['arms'] if (EVAL / a / 'labels.json').exists()]
    L = {a: get(EVAL / a / 'labels.json')['contexts'] for a in arms}
    rng = np.random.default_rng(20261208)
    table = {a: {c['id']: {'pass_rate': float(rate(L[a][c['id']]['rows']).mean()) if len(rate(L[a][c['id']]['rows'])) else None,
                           'scorable': len(rate(L[a][c['id']]['rows'])), 'n': L[a][c['id']]['n'],
                           'pass_over_all': L[a][c['id']]['pass'] / L[a][c['id']]['n'],
                           'length_capped': L[a][c['id']]['length_capped']} for c in ev['contexts']} for a in arms}

    def lab(a, c):  # label per j: 1, 0 or nan (None)
        r = sorted(L[a][c]['rows'], key=lambda x: x['j'])
        return np.array([np.nan if x['label'] is None else x['label'] for x in r], dtype=float)

    def diff(a, b, c, B=2000):
        x, y = lab(a, c), lab(b, c)
        assert len(x) == len(y)
        if np.isnan(x).all() or np.isnan(y).all():
            return None
        d = np.nanmean(x) - np.nanmean(y)
        bs = []
        for _ in range(B):
            k = rng.integers(0, len(x), len(x))
            if np.isnan(x[k]).all() or np.isnan(y[k]).all():
                continue
            bs.append(np.nanmean(x[k]) - np.nanmean(y[k]))
        x0, y0 = np.nan_to_num(x), np.nan_to_num(y)
        bs0 = [x0[k].mean() - y0[k].mean() for k in (rng.integers(0, len(x), len(x)) for _ in range(B))]
        return {'diff': float(d), 'ci95': [float(np.quantile(bs, .025)), float(np.quantile(bs, .975))],
                'diff_over_all': float(x0.mean() - y0.mean()),
                'ci95_over_all': [float(np.quantile(bs0, .025)), float(np.quantile(bs0, .975))]}
    tests = {}
    for c in plan['gated_contexts']:
        t = c.replace('-', '_')
        top, bot = f'top_{t}', f'bot_{t}'
        if top not in arms or bot not in arms:
            continue
        own = diff(top, bot, c)
        others = [diff(top, bot, o['id']) for o in ev['contexts'] if o['id'] != c]
        others = [x['diff'] for x in others if x]
        tests[c] = {'top_minus_bot': own, 'success': bool(own and own['ci95'][0] > 0),
                    'top_minus_rand': diff(top, 'rand', c) if 'rand' in arms else None,
                    'rand_minus_bot': diff('rand', bot, c) if 'rand' in arms else None,
                    'top_minus_bot_on_other_contexts_mean': float(np.mean(others)) if others else None,
                    'specificity': (own['diff'] - float(np.mean(others))) if own and others else None}
    out = {'arms_evaluated': arms, 'table': table, 'tests': tests}
    put(EVAL / 'result.json', out)
    lines = ['pass rate among scorable (scorable/n) per arm x context']
    for a in arms:
        lines.append(f'{a:16s} ' + '  '.join(f"{c}: {v['pass_rate'] if v['pass_rate'] is None else round(100 * v['pass_rate'], 1)} ({v['scorable']}/{v['n']})"
                                             for c, v in table[a].items()))
    for c, v in tests.items():
        lines.append(f"{c}: top-bot {v['top_minus_bot']}  success {v['success']}  top-rand {v['top_minus_rand']}  rand-bot {v['rand_minus_bot']}  "
                     f"specificity {v['specificity']}")
    (EVAL / 'result.txt').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    {'plan': plan, 'plan_hint': plan_hint, 'analyze': analyze}[sys.argv[1]](*sys.argv[2:])
