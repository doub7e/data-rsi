"""Calibration of the close-hazard metrics against held-out loop rate (criteria frozen in runs/loop-hazard/run.json).

    loop_hazard_analysis.py   -> runs/loop-hazard/{analysis.json, analysis.txt}

Inputs: runs/loop-hazard/models/<name>.npz (scripts/loop_hazard.py), base held-out labels
(scripts/loop_sft_eval.py::label), query-pack labels and prefixes, held-out loop rates
(scripts/loop_logprob_analysis.py::loop_rates).
Per sample j: e_t = log p('</think>' | completion[:t]) for t = 5..close, dot_t = completion[t-1] == '.'.
  H4      log sum_{dot, t < 4100} exp(e_t)       held-out, mean over samples per context, then contexts   PRIMARY
  Hq4     the same on the query samples, units = query prefixes                                          PRIMARY
  H_all   H4 over the whole reasoning;  H4_any  H4 over every position;  C_true  e at the sample's own close
  position (closed held-out samples);  H_loop  log sum over all dot positions of loop-labelled held-out samples.
A metric tracks if pooled Spearman vs loop rate <= -0.70 and within-group Spearman <= -0.50 in G1 and G2.
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import get, now, put, run_path  # noqa: E402
from contrast_analysis import spearman  # noqa: E402
from loop_logprob_analysis import CALIB, GROUPS, ONE, boot, loop_rates  # noqa: E402
from loop_sft_eval import label  # noqa: E402

RUN = 'loop-hazard'
METRICS = ['H4', 'Hq4', 'H_all', 'H4_any', 'C_true', 'H_loop']
WIN = 4 + 4096


def lse(x):
    m = x.max()
    return float(m + np.log(np.exp(x - m).sum()))


def labels():
    pack = get(run_path('loop-attr-32k') / 'query-pack.json')
    qmeta = {s['id']: (s['group'], s['label']) for s in pack['samples']}
    plan = get(run_path('loop-sft-eval') / 'base' / 'resample-plan.json')
    hlab = {}
    for ctx in plan['contexts']:
        if ctx['split'] != 'heldout':
            continue
        for j in range(ctx['n']):
            rec = get(run_path('loop-sft-eval') / 'base' / 'samples' / ctx['id'] / f's{j:03d}.json')
            hlab[f"{ctx['id']}/s{j:03d}"] = label(rec)[0]
    return qmeta, hlab


def units(x, qmeta, hlab):
    out = {m: defaultdict(list) for m in METRICS}
    off, e, dot = x['offsets'], x['e'].astype(np.float64), x['dot']
    for i, (kind, sid) in enumerate(zip(x['kind'], x['ids'])):
        kind, sid = str(kind), str(sid)
        ee, dd = e[off[i]:off[i + 1]], dot[off[i]:off[i + 1]]
        t = np.arange(5, 5 + len(ee))
        w4 = dd & (t < WIN)
        if kind == 'q':
            if w4.any():
                out['Hq4'][qmeta[sid][0]].append(lse(ee[w4]))
            continue
        c = sid.split('/')[0]
        if w4.any():
            out['H4'][c].append(lse(ee[w4]))
        if dd.any():
            out['H_all'][c].append(lse(ee[dd]))
        out['H4_any'][c].append(lse(ee[t < WIN]))
        if int(x['closed'][i]):
            out['C_true'][c].append(float(ee[-1]))
        if hlab[sid] == 'loop' and dd.any():
            out['H_loop'][c].append(lse(ee[dd]))
    return {m: {u: float(np.mean(v)) for u, v in d.items() if v} for m, d in out.items()}


def main():
    d = run_path(RUN)
    qmeta, hlab = labels()
    U = {f.stem: units(np.load(f), qmeta, hlab) for f in sorted((d / 'models').glob('*.npz')) if not f.name.endswith('.partial.npz')}
    rates = loop_rates()
    rng = np.random.default_rng(0)
    val = {m: {k: float(np.mean(list(u[m].values()))) for k, u in U.items()} for m in METRICS}
    res = {'at': now(), 'definition': __doc__, 'models_scored': sorted(U), 'loop_rate_heldout': rates, 'values': val,
           'units': {m: {k: len(u[m]) for k, u in U.items()} for m in METRICS}, 'calibration': {}}
    cal = [k for k in CALIB if k in U]
    res['calibration'] = {'models': cal, 'complete': len(cal) == len(CALIB), 'metrics': {}}
    if len(cal) >= 4:
        r = np.array([rates[k] for k in cal])
        for m in METRICS:
            v = np.array([val[m][k] for k in cal])
            rho = spearman(v, r)
            within = {g: spearman(np.array([val[m][k] for k in ks if k in U]), np.array([rates[k] for k in ks if k in U]))
                      for g, ks in GROUPS.items()}
            e = {'spearman_vs_loop_rate': rho, 'pearson': float(np.corrcoef(v, r)[0, 1]), 'spearman_within_group': within,
                 'tracks': bool(rho is not None and rho <= -0.70 and all(w is not None and w <= -0.50 for w in within.values()))}
            if 'sftq_ctrl_a' in U and 'sftq_ctrl_a_s2' in U:
                ks = sorted(set(U['sftq_ctrl_a'][m]) & set(U['sftq_ctrl_a_s2'][m]))
                e['A43_minus_A42'] = boot([U['sftq_ctrl_a_s2'][m][k] - U['sftq_ctrl_a'][m][k] for k in ks], rng)
            if 'sft1_top_short' in U:
                ks = sorted(set(U['sft1_top_short'][m]) & set(U['base'][m]))
                e['top_short_minus_base'] = boot([U['sft1_top_short'][m][k] - U['base'][m][k] for k in ks], rng)
            res['calibration']['metrics'][m] = e
        if res['calibration']['complete']:
            t = {m: res['calibration']['metrics'][m]['tracks'] for m in METRICS}
            res['decision'] = 'G1' if t['H4'] and t['Hq4'] else ('G2' if t['H4'] else 'G3')
    one = [k for k in ONE if k in U]
    if one:
        res['onestep'] = {m: {k: val[m][k] - val[m]['base'] for k in one} for m in METRICS}
    put(d / 'analysis.json', res)
    lines = ['model                 loop%   ' + '  '.join(f'{m:>9}' for m in METRICS)]
    for k in sorted(U, key=lambda k: rates.get(k, -1)):
        lines.append(f"{k:<20} {100 * rates[k] if k in rates else float('nan'):6.1f}   " + '  '.join(f'{val[m][k]:9.4f}' for m in METRICS))
    for m, e in res['calibration'].get('metrics', {}).items():
        a = e.get('A43_minus_A42', {})
        s = e.get('top_short_minus_base', {})
        lines.append(f"CAL {m:<7} rho {e['spearman_vs_loop_rate']:+.3f} pearson {e['pearson']:+.3f} within {json.dumps({g: round(w, 3) for g, w in e['spearman_within_group'].items()})} tracks {e['tracks']}"
                     + (f" | A43-A42 {a['diff']:+.3f} [{a['ci95'][0]:+.3f},{a['ci95'][1]:+.3f}]" if a else '')
                     + (f" | top_short-base {s['diff']:+.3f} [{s['ci95'][0]:+.3f},{s['ci95'][1]:+.3f}]" if s else ''))
    lines.append(f"DECISION {res.get('decision')}")
    (d / 'analysis.txt').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
