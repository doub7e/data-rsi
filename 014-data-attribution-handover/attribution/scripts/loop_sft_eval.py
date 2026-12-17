"""Score the continued-SFT causal check: runaway-loop rate per condition on identical prefixes and seeds.

    loop_sft_eval.py   -> runs/loop-sft-eval/result.json

Label per sample (same detector as loop-resample): loop = token cap reached and the reasoning's sentence-dup
>= 0.3; act = stopped, reasoning closed, parseable JSON action; other = everything else.
Uncertainty: bootstrap over prefixes (contexts), 10,000 resamples, paired across conditions because
every condition used the same prefixes and seeds.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import now, put, run_path  # noqa: E402
from loop_labels import loop_stats  # noqa: E402
from loop_pack import parse_json  # noqa: E402

CONDS = ['base', 'top', 'bottom', 'random', 'random_len', 'top_short']
EMPTY = '<think>\n\n</think>\n\n'


def label(rec):
    t = rec['text']
    body = t[len(EMPTY):] if t.startswith(EMPTY) else t
    think = body.split('</think>')[0]
    dup = loop_stats(think)[0]
    if rec['finish_reason'] == 'length' and dup >= 0.3:
        return 'loop', len(rec['completion_token_ids'])
    if rec['finish_reason'] == 'stop' and '</think>' in body and dup < 0.3 and \
            parse_json(body.split('</think>', 1)[1]):
        return 'act', len(rec['completion_token_ids'])
    return 'other', len(rec['completion_token_ids'])


def main():
    root = run_path('loop-sft-eval')
    plan = json.load(open(root / 'base' / 'resample-plan.json'))
    ctxs = plan['contexts']
    # Y[cond][split] -> array [n_ctx, n_samples] of loop indicators (and act, tokens)
    data = {}
    for c in CONDS:
        per = {}
        for ctx in ctxs:
            rows = []
            for j in range(ctx['n']):
                rec = json.load(open(root / c / 'samples' / ctx['id'] / f's{j:03d}.json'))
                assert rec['seed'] == ctx['seed_base'] + j
                rows.append(label(rec))
            per[ctx['id']] = rows
        data[c] = per
    out = {'at': now(), 'definition': __doc__, 'conditions': {}, 'contrasts': {}, 'per_context': {}}
    rng = np.random.default_rng(0)
    for split in ['heldout', 'insample']:
        ids = [x['id'] for x in ctxs if x['split'] == split]
        L = {c: np.array([[l == 'loop' for l, _ in data[c][i]] for i in ids], float) for c in CONDS}
        A = {c: np.array([[l == 'act' for l, _ in data[c][i]] for i in ids], float) for c in CONDS}
        T = {c: np.array([[n for _, n in data[c][i]] for i in ids], float) for c in CONDS}
        boots = rng.integers(0, len(ids), size=(10000, len(ids)))
        for c in CONDS:
            rate = L[c].mean()
            bs = L[c].mean(1)[boots].mean(1)
            out['conditions'].setdefault(c, {})[split] = {
                'loop_rate': float(rate), 'loop_ci95': [float(np.quantile(bs, .025)), float(np.quantile(bs, .975))],
                'act_rate': float(A[c].mean()), 'mean_completion_tokens': float(T[c].mean()),
                'n_samples': int(L[c].size), 'n_contexts': len(ids)}
        pairs = [('top', 'base'), ('top', 'random'), ('top', 'random_len'), ('top', 'bottom'), ('bottom', 'base'),
                 ('random', 'base'), ('random_len', 'base'), ('top_short', 'top'), ('top_short', 'base'),
                 ('random_len', 'random')]
        for a, b in pairs:
            d = L[a].mean(1) - L[b].mean(1)
            bs = d[boots].mean(1)
            out['contrasts'].setdefault(f'{a}-{b}', {})[split] = {
                'diff': float(d.mean()), 'ci95': [float(np.quantile(bs, .025)), float(np.quantile(bs, .975))],
                'p_le_0': float((bs <= 0).mean()), 'contexts_up': int((d > 0).sum()), 'contexts_down': int((d < 0).sum())}
        for i in ids:
            out['per_context'][i] = {c: float(np.mean([l == 'loop' for l, _ in data[c][i]])) for c in CONDS}
    C = out['conditions']
    out['metrics'] = {f'{c}_heldout_loop_percent': 100 * C[c]['heldout']['loop_rate'] for c in CONDS}
    out['metrics'].update({f'{c}_heldout_act_percent': 100 * C[c]['heldout']['act_rate'] for c in CONDS})
    out['metrics'].update({'heldout_samples_per_condition': C['base']['heldout']['n_samples'],
                           'insample_samples_per_condition': C['base']['insample']['n_samples']})
    out['protocol'] = 'runs/loop-sft-eval/<cond>/resample-plan.json; scripts/loop_sft_eval.py'
    out['limitations'] = [
        'training side (runs/loop-sft) dropped turns after token 32,768, which carry most of the LoRIF score of the top rows',
        'held-out contexts: one loop-capped chatml call per task with prompt <= 16,000 tokens (selection rule in eval-heldout-contexts.json)',
        'single-turn resampling at fixed prefixes, not full agent episodes; one training seed per condition']
    put(root / 'result.json', out)
    for split in ['heldout', 'insample']:
        print(f'== {split}')
        for c in CONDS:
            r = out['conditions'][c][split]
            print(f"  {c:<11} loop {r['loop_rate']:.3f} [{r['loop_ci95'][0]:.3f},{r['loop_ci95'][1]:.3f}]  act {r['act_rate']:.3f}  tokens {r['mean_completion_tokens']:.0f}  n={r['n_samples']}")
        for k, v in out['contrasts'].items():
            x = v[split]
            print(f"  {k:<20} {x['diff']:+.3f} [{x['ci95'][0]:+.3f},{x['ci95'][1]:+.3f}] P(<=0)={x['p_le_0']:.4f} ctx up/down {x['contexts_up']}/{x['contexts_down']}")


if __name__ == '__main__':
    main()
