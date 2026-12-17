"""Calibration and one-step analysis of the teacher-forced log-probs (criteria frozen in runs/loop-logprob/run.json).

    loop_logprob_analysis.py   -> runs/loop-logprob/{analysis.json, analysis.txt}

Inputs: runs/loop-logprob/models/<name>.npz (scripts/loop_logprob.py); query pack and exact score rows of
runs/loop-attr-32k (||S_j|| over the 9,437 index rows, scope full, released model); base held-out sample labels
(scripts/loop_sft_eval.py::label on runs/loop-sft-eval/base); held-out loop rates of runs/loop-sft-eval,
runs/loop-sft-qnorm-eval and (when present) runs/loop-onestep-eval.
Metrics per model (definitions in run.json): Q_qnorm, Q_raw (11 query prefixes), Q_held (21 held-out contexts),
B4 (all held-out samples, first 4,096 body tokens), B_loop (loop-labelled held-out samples, whole reasoning).
Each metric is a mean over units (prefixes or contexts) of a per-unit value, so differences between models are
bootstrapped over units (10,000 draws, seed 0).
Amendment A1 (2026-12-07, before any metric value was computed; GPT-6.2-Astra review
~/.cache/codex-collab/runs/20261207-164257-onestep-code-review-3850613/reply.md):
  - calibration: the 5 runs/loop-sft-qnorm models all loop more than the 6 others, so a group indicator alone gets
    Spearman 0.87.  A metric now tracks only if the pooled Spearman >= 0.70 AND the within-group Spearman >= 0.50 in
    both groups (G1 = base + runs/loop-sft, G2 = runs/loop-sft-qnorm), expected direction.
  - one step: training weights rows by target tokens (HF Trainer num_items_in_batch), so the token-weighted prediction
    128 * sum(n_i c_i) / sum(n_i) (n_i = trained target tokens, runs/trajectory-index-32k records) is reported beside the
    frozen row sum.
  - decision: validity first.  A fresh AdamW's first step is ~ lr * sign(g), not the preconditioned direction LoRIF
    scores, so a failed primary says the ranking does not predict this intervention, not that LoRIF's local
    approximation fails.  D0 = validity fails (noise floor), D2 = primary passes, D3a = top - ctrl significantly < 0,
    D3b = interval spans 0 (undecided).
  - B_loop is the mean over the whole reasoning of loop-labelled samples (includes reasoning before the loop starts),
    not an exit hazard after loop onset.
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import get, now, put, run_path  # noqa: E402
from contrast_analysis import spearman  # noqa: E402
from loop_sft_eval import label  # noqa: E402

CALIB = ['base', 'sft1_top', 'sft1_bottom', 'sft1_random', 'sft1_random_len', 'sft1_top_short',
         'sftq_top', 'sftq_top_s2', 'sftq_ctrl_a', 'sftq_ctrl_a_s2', 'sftq_ctrl_b']
ONE = ['one_top', 'one_top_s2', 'one_ctrl_a', 'one_ctrl_b', 'one_random', 'one_bottom']
METRICS = ['Q_qnorm', 'Q_raw', 'Q_held', 'B4', 'B_loop']
SIGN = {'Q_qnorm': 1, 'Q_raw': 1, 'Q_held': 1, 'B4': -1, 'B_loop': -1}
GROUPS = {'G1_base_sft': CALIB[:6], 'G2_sft_qnorm': CALIB[6:]}


def token_weighted_prediction():
    import glob
    from common import ROOT
    c = np.load(ROOT / get(run_path('loop-onestep') / 'plan.json')['source'])
    tt = np.zeros(len(c))
    for f in glob.glob(str(run_path('trajectory-index-32k') / 'factors' / 'shard-*.json')):
        for x in get(f)['records']:
            tt[x['row']] = x['target_tokens']
    assert (tt > 0).all()
    conds = get(run_path('loop-onestep') / 'plan.json')['conditions']
    return {k: float(len(v) * (tt[v] * c[v]).sum() / tt[v].sum()) for k, v in conds.items()}


def loop_rates():
    out = {}
    r = get(run_path('loop-sft-eval') / 'result.json')['conditions']
    out['base'] = r['base']['heldout']['loop_rate']
    for c in ['top', 'bottom', 'random', 'random_len', 'top_short']:
        out[f'sft1_{c}'] = r[c]['heldout']['loop_rate']
    r = get(run_path('loop-sft-qnorm-eval') / 'result.json')['conditions']
    for c in ['top', 'top_s2', 'ctrl_a', 'ctrl_a_s2', 'ctrl_b']:
        out[f'sftq_{c}'] = r[c]['heldout']['loop_rate']
    f = run_path('loop-onestep-eval') / 'result.json'
    if f.exists():
        r = get(f)['conditions']
        for c in ['top', 'top_s2', 'ctrl_a', 'ctrl_b', 'random', 'bottom']:
            if c in r:
                out[f'one_{c}'] = r[c]['heldout']['loop_rate']
        if 'base_b300' in r:
            out['base_b300_sampling'] = r['base_b300']['heldout']['loop_rate']
    return out


def setup():
    pack = get(run_path('loop-attr-32k') / 'query-pack.json')
    meta = {s['id']: s for s in pack['samples']}
    z = np.load(run_path('loop-attr-32k') / 'scores-b300.npz', allow_pickle=True)
    rows = {(a, b): i for i, (a, b) in enumerate(zip(z['row_sample'], z['row_scope']))}
    norms, stored_nll = {}, {}
    for sid, s in meta.items():
        if s['kind'] == 'loop' and s['label'] in (0, 1):
            i = rows[(sid, 'full')]
            norms[sid] = float(np.linalg.norm(z['exact'][i].astype(np.float64)))
            stored_nll[sid] = float(z['nll'][i])
    plan = get(run_path('loop-sft-eval') / 'base' / 'resample-plan.json')
    hlab = {}
    for ctx in plan['contexts']:
        if ctx['split'] != 'heldout':
            continue
        for j in range(ctx['n']):
            rec = get(run_path('loop-sft-eval') / 'base' / 'samples' / ctx['id'] / f's{j:03d}.json')
            hlab[f"{ctx['id']}/s{j:03d}"] = label(rec)[0]
    return meta, norms, stored_nll, hlab


def units(x, meta, norms, hlab):
    """Per-unit values of every metric for one model: {metric: {unit: value}}."""
    out = {m: {} for m in METRICS}
    lp = {str(i): s / n for i, s, n in zip(x['q_ids'], x['q_lp_sum'], x['q_lp_n'])}
    g = defaultdict(lambda: {0: [], 1: []})
    for sid, v in lp.items():
        g[meta[sid]['group']][meta[sid]['label']].append(sid)
    for p, v in g.items():
        if v[0] and v[1]:
            out['Q_qnorm'][p] = np.mean([lp[s] / norms[s] for s in v[1]]) - np.mean([lp[s] / norms[s] for s in v[0]])
            out['Q_raw'][p] = np.mean([lp[s] for s in v[1]]) - np.mean([lp[s] for s in v[0]])
    hid = [str(i) for i in x['h_ids']]
    hlp = dict(zip(hid, x['h_lp_sum'] / x['h_lp_n']))
    b4 = {h: s / n for h, s, n in zip(hid, x['h_b4_sum'], x['h_b4_n']) if n > 0}
    bf = {h: s / n for h, s, n in zip(hid, x['h_b_sum'], x['h_b_n']) if n > 0}
    ctx = defaultdict(list)
    for h in hid:
        ctx[h.split('/')[0]].append(h)
    for c, hs in ctx.items():
        lo = [h for h in hs if hlab[h] == 'loop']
        ac = [h for h in hs if hlab[h] == 'act']
        if lo and ac:
            out['Q_held'][c] = np.mean([hlp[h] for h in lo]) - np.mean([hlp[h] for h in ac])
        v = [b4[h] for h in hs if h in b4]
        if v:
            out['B4'][c] = float(np.mean(v))
        v = [bf[h] for h in lo if h in bf]
        if v:
            out['B_loop'][c] = float(np.mean(v))
    return out


def boot(d, rng, n=10000):
    d = np.asarray(d, float)
    b = d[rng.integers(0, len(d), (n, len(d)))].mean(1)
    return {'diff': float(d.mean()), 'ci95': [float(np.quantile(b, .025)), float(np.quantile(b, .975))],
            'p_le_0': float((b <= 0).mean()), 'units': len(d), 'units_up': int((d > 0).sum()), 'units_down': int((d < 0).sum())}


def main():
    d = run_path('loop-logprob')
    meta, norms, stored_nll, hlab = setup()
    U = {}
    for f in sorted((d / 'models').glob('*.npz')):
        if f.name.endswith('.partial.npz'):
            continue
        U[f.stem] = units(np.load(f), meta, norms, hlab)
    base_x = np.load(d / 'models' / 'base.npz')
    nll = {str(i): -s / n for i, s, n in zip(base_x['q_ids'], base_x['q_lp_sum'], base_x['q_lp_n'])}
    diff = np.array([abs(nll[k] - stored_nll[k]) for k in nll])
    rates = loop_rates()
    rng = np.random.default_rng(0)
    val = {m: {k: float(np.mean(list(u[m].values()))) for k, u in U.items()} for m in METRICS}
    res = {'at': now(), 'definition': __doc__, 'models_scored': sorted(U), 'loop_rate_heldout': rates,
           'values': val, 'nll_check': {'median_abs_diff': float(np.median(diff)), 'max_abs_diff': float(diff.max()),
                                         'passed': bool(np.median(diff) < 2e-3)},
           'units': {m: {k: len(u[m]) for k, u in U.items()} for m in METRICS}}
    if 'base_rep' in U:
        res['replay_noise_base_rep_minus_base'] = {m: val[m]['base_rep'] - val[m]['base'] for m in METRICS}
    # calibration
    cal = [k for k in CALIB if k in U]
    res['calibration'] = {'models': cal, 'complete': len(cal) == len(CALIB), 'metrics': {}}
    if len(cal) >= 4:
        r = np.array([rates[k] for k in cal])
        for m in METRICS:
            v = np.array([val[m][k] for k in cal])
            rho = spearman(v, r)
            within = {g: spearman(np.array([val[m][k] for k in ks if k in U]), np.array([rates[k] for k in ks if k in U]))
                      for g, ks in GROUPS.items()}
            res['calibration']['metrics'][m] = {'spearman_vs_loop_rate': rho, 'pearson': float(np.corrcoef(v, r)[0, 1]),
                                                'spearman_within_group': within,
                                                'tracks_pooled_only': bool(rho is not None and SIGN[m] * rho >= 0.70),
                                                'tracks': bool(rho is not None and SIGN[m] * rho >= 0.70 and
                                                               all(w is not None and SIGN[m] * w >= 0.50 for w in within.values())),
                                                'orderings': {o: bool(SIGN[m] * (val[m][a] - val[m][b]) > 0)
                                                              for o, (a, b) in {'A43>A42': ('sftq_ctrl_a_s2', 'sftq_ctrl_a'),
                                                                                'top42>A42': ('sftq_top', 'sftq_ctrl_a'),
                                                                                'A43>top43': ('sftq_ctrl_a_s2', 'sftq_top_s2')}.items()
                                                              if a in val[m] and b in val[m]}}
            # paired: largest observed behaviour change, ctrl_a seed 43 vs 42
            if 'sftq_ctrl_a' in U and 'sftq_ctrl_a_s2' in U:
                ks = sorted(set(U['sftq_ctrl_a'][m]) & set(U['sftq_ctrl_a_s2'][m]))
                res['calibration']['metrics'][m]['A43_minus_A42'] = boot(
                    [SIGN[m] * (U['sftq_ctrl_a_s2'][m][k] - U['sftq_ctrl_a'][m][k]) for k in ks], rng)
        res['calibration']['query_valid'] = res['calibration']['metrics']['Q_qnorm']['tracks']
        res['calibration']['any_metric_tracks'] = [m for m in METRICS if res['calibration']['metrics'][m]['tracks']]
    # one step
    one = [k for k in ONE if k in U]
    res['onestep'] = {'arms': one, 'complete': len(one) == len(ONE)}
    if all(k in U for k in ['one_top', 'one_ctrl_a', 'one_ctrl_b']):
        pred = get(run_path('loop-onestep') / 'plan.json')['predicted_contrast_sum']
        pred_tok = token_weighted_prediction()
        res['onestep']['prediction_token_weighted'] = pred_tok
        o = {}
        for m in METRICS:
            ks = sorted(set.intersection(*[set(U[k][m]) for k in one + ['base']]))
            per = {k: np.array([U[k][m][u] - U['base'][m][u] for u in ks]) for k in one}
            ctrl = (per['one_ctrl_a'] + per['one_ctrl_b']) / 2
            e = {'delta_vs_base': {k: float(per[k].mean()) for k in one},
                 'top_minus_ctrl': boot(per['one_top'] - ctrl, rng)}
            if 'one_bottom' in per:
                e['ctrl_minus_bottom'] = boot(ctrl - per['one_bottom'], rng)
            if 'one_top_s2' in per:
                e['top_minus_top_s2'] = float((per['one_top'] - per['one_top_s2']).mean())
            arms5 = [k for k in ['one_top', 'one_random', 'one_ctrl_a', 'one_ctrl_b', 'one_bottom'] if k in per]
            if len(arms5) >= 4:
                e['spearman_pred_vs_delta'] = spearman(np.array([pred[k[4:]] for k in arms5]), np.array([per[k].mean() for k in arms5]))
                e['spearman_pred_tokw_vs_delta'] = spearman(np.array([pred_tok[k[4:]] for k in arms5]), np.array([per[k].mean() for k in arms5]))
            o[m] = e
        P = o['Q_qnorm']
        gap = abs(P['top_minus_ctrl']['diff'])
        valid = {'top_s2_replicate_small': bool('top_minus_top_s2' in P and abs(P['top_minus_top_s2']) < 0.25 * gap),
                 'base_rep_small': bool('replay_noise_base_rep_minus_base' in res and abs(res['replay_noise_base_rep_minus_base']['Q_qnorm']) < 0.25 * gap),
                 'nll_check': res['nll_check']['passed']}
        passed = bool(P['top_minus_ctrl']['ci95'][0] > 0 and 'ctrl_minus_bottom' in P and P['ctrl_minus_bottom']['ci95'][0] > 0)
        res['onestep'].update(metrics=o, validity=valid, primary_passed=passed, primary_valid=all(valid.values()))
    # decision
    c = res['calibration']
    if c.get('complete') and res['onestep'].get('complete'):
        t = res['onestep']['metrics']['Q_qnorm']['top_minus_ctrl']
        if not c['query_valid']:
            res['decision'] = 'D1'
        elif not res['onestep']['primary_valid']:
            res['decision'] = 'D0'
        elif res['onestep']['primary_passed']:
            res['decision'] = 'D2'
        else:
            res['decision'] = 'D3a' if t['ci95'][1] < 0 else 'D3b'
    put(d / 'analysis.json', res)
    lines = [f"NLL check {json.dumps(res['nll_check'])}", f"replay {json.dumps(res.get('replay_noise_base_rep_minus_base'))}"]
    lines.append('model                 loop%   ' + '  '.join(f'{m:>10}' for m in METRICS))
    for k in sorted(U, key=lambda k: rates.get(k, -1)):
        lines.append(f"{k:<20} {100 * rates[k] if k in rates else float('nan'):6.1f}   " + '  '.join(f'{val[m][k]:10.5f}' for m in METRICS))
    for m, e in res['calibration'].get('metrics', {}).items():
        lines.append(f"CAL {m:<8} rho {e['spearman_vs_loop_rate']:+.3f} pearson {e['pearson']:+.3f} within {json.dumps(e['spearman_within_group'])} tracks {e['tracks']} (pooled-only {e['tracks_pooled_only']}) orderings {e['orderings']}"
                     + (f" A43-A42 {e['A43_minus_A42']['diff']:+.5f} [{e['A43_minus_A42']['ci95'][0]:+.5f},{e['A43_minus_A42']['ci95'][1]:+.5f}]" if 'A43_minus_A42' in e else ''))
    for m, e in res['onestep'].get('metrics', {}).items():
        t = e['top_minus_ctrl']
        lines.append(f"ONE {m:<8} top-ctrl {t['diff']:+.6f} [{t['ci95'][0]:+.6f},{t['ci95'][1]:+.6f}] up/down {t['units_up']}/{t['units_down']}"
                     + (f" | ctrl-bottom {e['ctrl_minus_bottom']['diff']:+.6f} [{e['ctrl_minus_bottom']['ci95'][0]:+.6f},{e['ctrl_minus_bottom']['ci95'][1]:+.6f}]" if 'ctrl_minus_bottom' in e else '')
                     + (f" | top-top_s2 {e['top_minus_top_s2']:+.6f}" if 'top_minus_top_s2' in e else '')
                     + (f" | rho(pred) {e['spearman_pred_vs_delta']:+.2f}" if 'spearman_pred_vs_delta' in e else ''))
        lines.append('      delta vs base: ' + ', '.join(f"{k[4:]} {v:+.6f}" for k, v in e['delta_vs_base'].items()))
    lines.append(f"ONESTEP primary_passed {res['onestep'].get('primary_passed')} valid {res['onestep'].get('validity')}")
    lines.append(f"DECISION {res.get('decision')}")
    (d / 'analysis.txt').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
