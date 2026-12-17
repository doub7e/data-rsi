"""Analysis of runs/sgd-adam-step (criteria frozen in runs/sgd-adam-step/run.json).

    sgd_adam_step_analysis.py   -> runs/sgd-adam-step/{result.json, result.txt}

Validity V1-V4, eta* (function-change matching), then P1 length contrasts (21-context paired bootstrap, 10,000 draws,
seed 0), P2 Spearman of -dH4 with the LoRIF arm predictions, P3 linearity (lin vs dH4; <g, grad H4> vs P_hazard),
P4 exact vs rounded, plus descriptive dose curves over the eta grid.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import get, now, put, run_path  # noqa: E402
from contrast_analysis import spearman  # noqa: E402

RUN = 'sgd-adam-step'
ARMS = ['random', 'ctrl_a', 'top', 'bottom', 'band2', 'ctrl_band2', 'hz_top', 'hz_ctrl', 'hz_bot']
CONTRASTS = [('random', 'ctrl_a'), ('ctrl_band2', 'ctrl_a'), ('hz_top', 'hz_ctrl'), ('hz_ctrl', 'hz_bot'), ('top', 'ctrl_a')]


def pearson(x, y):
    return float(np.corrcoef(np.asarray(x, float), np.asarray(y, float))[0, 1])


def boot(d, rng, n=10000):
    d = np.asarray(d, float)
    b = d[rng.integers(0, len(d), (n, len(d)))].mean(1)
    return {'diff': float(d.mean()), 'ci95': [float(np.quantile(b, .025)), float(np.quantile(b, .975))],
            'p_le_0': float((b <= 0).mean()), 'contexts_up': int((d > 0).sum()), 'contexts_down': int((d < 0).sum()), 'n': len(d)}


def main():
    d = run_path(RUN)
    A = {a: get(d / 'arms' / f'{a}.json') for a in ARMS if (d / 'arms' / f'{a}.json').exists()}
    missing = [a for a in ARMS if a not in A]
    jobs = {f.stem: get(f) for f in sorted((d / 'jobs').glob('*.json'))}
    loc = get(run_path('loop-hzstep-eval') / 'result.json')
    P = {k: loc['local_test'][k]['pred'] for k in ['hazard', 'old_qnorm']}
    loop_adam = {c: v['heldout']['loop_rate'] for c, v in loc['conditions'].items()}
    out = {'at': now(), 'definition': __doc__, 'arms': list(A), 'missing_arms': missing}

    # ---- validity
    v = {'V1': {a: {'loss_rel_diff': r['loss_rel_diff'], 'grad_norm_rel_diff': r['grad_norm_rel_diff'],
                    'ok': r['loss_rel_diff'] < 0.01 and r['grad_norm_rel_diff'] < 0.03} for a, r in A.items()},
         'V2': {a: {**r['adam_repro'], 'ok': r['adam_repro']['equal_on_union_of_changed'] >= 0.95
                    and r['adam_repro']['saved_changed_sign_matches_minus_g'] >= 0.99} for a, r in A.items()},
         'V3': {h: {**j['check_vs_loop_hazard'], 'ok': abs(j['check_vs_loop_hazard']['H4_new'] - j['check_vs_loop_hazard']['H4_ref']) < 0.05
                    and j['check_vs_loop_hazard']['mean_abs_diff'] < 0.05} for h, j in jobs.items()},
         'V4': {}, 'V5': {}}
    for a, r in A.items():
        V = r['variants']
        if 'chk_A_round_via_exact' in V:
            x, y = V['chk_A_round_via_exact'], V['A_round']
            v['V4'][a] = {'H4_exact_path': x['H4'], 'H4_weights': y['H4'], 'dH4_weights': y['dH4'],
                          'ok': abs(x['H4'] - y['H4']) <= 0.02 + 0.02 * abs(y['dH4'])}
        for tag, full in [('A', 'A_exact'), ('S1', 'S_exact_1')]:
            if f'chk_fd_{tag}_p' in V and full in V:
                fd = (V[f'chk_fd_{tag}_p']['H4'] - V[f'chk_fd_{tag}_m']['H4']) / 0.2
                lin = V[full]['lin']
                v['V5'][f'{a}:{tag}'] = {'fd_slope_full_step': fd, 'lin_full_step': lin, 'dH4_full_step': V[full]['dH4'],
                                         'ok': abs(fd - lin) <= 0.2 * abs(lin) + 0.02}
    v['all_ok'] = all(x['ok'] for k in ['V1', 'V2', 'V3', 'V4', 'V5'] for x in v[k].values()) and bool(v['V4']) and bool(v['V5'])
    out['validity'] = v

    # ---- eta* (separately for round and exact cells)
    etas = sorted(set.intersection(*[set(r['etas']) for r in A.values()]))
    med = lambda k, f='M': float(np.median([r['variants'][k][f] for r in A.values()]))  # noqa: E731
    es = {}
    for kind in ['round', 'exact']:
        MA, MS = med(f'A_{kind}'), {e: med(f'S_{kind}_{e:g}') for e in etas}
        star = min(etas, key=lambda e: abs(np.log(MS[e]) - np.log(MA)))
        NA, NS = med(f'A_{kind}', 'norm'), {e: med(f'S_{kind}_{e:g}', 'norm') for e in etas}
        LA, LS = med(f'A_{kind}', 'train_loss_1st'), {e: med(f'S_{kind}_{e:g}', 'train_loss_1st') for e in etas}
        es[kind] = {'eta_star': star, 'at_grid_end': star in (etas[0], etas[-1]), 'M_A': MA, 'M_S': MS,
                    'per_arm_M_ratio_S_over_A': {a: r['variants'][f'S_{kind}_{star:g}']['M'] / r['variants'][f'A_{kind}']['M'] for a, r in A.items()},
                    'reference_norm_matched': min(etas, key=lambda e: abs(np.log(NS[e]) - np.log(NA))), 'norm_A': NA, 'norm_S': NS,
                    'reference_train_loss_matched': min(etas, key=lambda e: abs(np.log(abs(LS[e])) - np.log(abs(LA)))),
                    'train_loss_1st_A': LA, 'train_loss_1st_S': LS}
    out['eta_star'] = es
    fams = {'A_round': 'A_round', 'A_exact': 'A_exact', 'A_LF': 'A_LF',
            'S_round': f"S_round_{es['round']['eta_star']:g}", 'S_exact': f"S_exact_{es['exact']['eta_star']:g}"}
    arms = list(A)
    # ---- per-arm table
    table = {}
    for a, r in A.items():
        table[a] = {'loop_rate_adam': loop_adam.get(a), 'P_hazard': P['hazard'][a], 'P_old': P['old_qnorm'][a],
                    'g_dot_gradH4': r['g_dot_gradH4'], 'grad_norm': r['grad_norm'], 'target_tokens': r['target_tokens'],
                    **{f'dH4_{f}': r['variants'][k]['dH4'] for f, k in fams.items()},
                    **{f'lin_{f}': r['variants'][k]['lin'] for f, k in fams.items()},
                    **{f'M_{f}': r['variants'][k]['M'] for f, k in fams.items()}}
    out['table'] = table

    # ---- P1 contrasts: C per context, paired bootstrap of differences of C between cells (same draws)
    ctx_ids = sorted(set.intersection(*[set(A[a]['variants'][k]['H4_ctx']) for a in arms for k in fams.values()]))
    rng = np.random.default_rng(0)
    draws = rng.integers(0, len(ctx_ids), (10000, len(ctx_ids)))

    def C(x, y, k):
        return np.array([A[x]['variants'][k]['H4_ctx'][i] - A[y]['variants'][k]['H4_ctx'][i] for i in ctx_ids])

    def bt(d):
        b = d[draws].mean(1)
        return {'diff': float(d.mean()), 'ci95': [float(np.quantile(b, .025)), float(np.quantile(b, .975))],
                'p_le_0': float((b <= 0).mean()), 'contexts_up': int((d > 0).sum()), 'contexts_down': int((d < 0).sum()), 'n': len(d)}
    P1 = {}
    for x, y in CONTRASTS:
        if x in A and y in A:
            c = {f: C(x, y, k) for f, k in fams.items()}
            P1[f'{x}-{y}'] = {**{f: bt(c[f]) for f in fams},
                              'A_exact-S_exact': bt(c['A_exact'] - c['S_exact']), 'A_round-S_round': bt(c['A_round'] - c['S_round']),
                              'A_exact-A_round': bt(c['A_exact'] - c['A_round']), 'S_exact-S_round': bt(c['S_exact'] - c['S_round']),
                              'A_round-A_LF': bt(c['A_round'] - c['A_LF'])}
    out['P1'] = P1

    # secondary: per-arm matched-M SGD (interpolate dH4_S over log M_S to the arm's own M_A)
    mm = {}
    for kind in ['round', 'exact']:
        for a, r in A.items():
            xs = np.log([r['variants'][f'S_{kind}_{e:g}']['M'] for e in etas])
            ys = np.array([r['variants'][f'S_{kind}_{e:g}']['dH4'] for e in etas])
            o = np.argsort(xs)
            t = np.log(r['variants'][f'A_{kind}']['M'])
            mm.setdefault(kind, {})[a] = {'dH4_S_at_M_A': float(np.interp(t, xs[o], ys[o])), 'inside_grid': bool(xs.min() <= t <= xs.max()),
                                          'dH4_A': r['variants'][f'A_{kind}']['dH4']}
        for x, y in CONTRASTS[:2]:
            if x in A and y in A:
                mm[kind][f'C_{x}-{y}'] = {'S_matched': mm[kind][x]['dH4_S_at_M_A'] - mm[kind][y]['dH4_S_at_M_A'],
                                          'A': mm[kind][x]['dH4_A'] - mm[kind][y]['dH4_A']}
    out['matched_M'] = mm

    # ---- P2 ranking, P3 linearity, P4 rounding
    P2, P3, P4 = {}, {}, {}
    for f, k in fams.items():
        neg = [-A[a]['variants'][k]['dH4'] for a in arms]
        P2[f] = {'spearman_vs_P_hazard': spearman(neg, [P['hazard'][a] for a in arms]),
                 'spearman_vs_P_old': spearman(neg, [P['old_qnorm'][a] for a in arms]),
                 'spearman_vs_loop_rate_adam': spearman(neg, [loop_adam[a] for a in arms])}
        lin = [A[a]['variants'][k]['lin'] for a in arms]
        dh = [A[a]['variants'][k]['dH4'] for a in arms]
        P3[f] = {'pearson_lin_vs_dH4': pearson(lin, dh), 'spearman_lin_vs_dH4': spearman(lin, dh),
                 'slope_dH4_on_lin': float(np.polyfit(lin, dh, 1)[0])}
    # an SGD step -eta g moves H4 by -eta <g, grad H4>: > 0 means more looping, like P > 0
    P3['g_dot_gradH4_vs_P_hazard_spearman'] = spearman([A[a]['g_dot_gradH4'] for a in arms], [P['hazard'][a] for a in arms])
    P3['g_dot_gradH4_vs_P_old_spearman'] = spearman([A[a]['g_dot_gradH4'] for a in arms], [P['old_qnorm'][a] for a in arms])
    for opt in ['A', 'S']:
        x = [A[a]['variants'][fams[f'{opt}_exact']]['dH4'] for a in arms]
        y = [A[a]['variants'][fams[f'{opt}_round']]['dH4'] for a in arms]
        P4[opt] = {'spearman_exact_vs_round': spearman(x, y), 'pearson': pearson(x, y)}
    out.update(P2=P2, P3=P3, P4=P4)

    # ---- dose curves (descriptive)
    dose = {}
    for e in etas:
        for kind in ['S_round', 'S_exact']:
            k = f'{kind}_{e:g}'
            neg = [-A[a]['variants'][k]['dH4'] for a in arms]
            c = {f'{x}-{y}': A[x]['variants'][k]['dH4'] - A[y]['variants'][k]['dH4'] for x, y in CONTRASTS[:2] if x in A and y in A}
            ref = 'A_' + kind.split('_')[1]
            dose.setdefault(kind, {})[f'{e:g}'] = {'M': float(np.median([A[a]['variants'][k]['M'] for a in arms])),
                                                   'spearman_vs_P_hazard': spearman(neg, [P['hazard'][a] for a in arms]),
                                                   'spearman_vs_P_old': spearman(neg, [P['old_qnorm'][a] for a in arms]),
                                                   f'spearman_vs_{ref}': spearman([A[a]['variants'][k]['dH4'] for a in arms],
                                                                                  [A[a]['variants'][ref]['dH4'] for a in arms]),
                                                   **c}
    out['dose'] = dose

    # ---- interpretation (run.json amendment_1)
    ok = v['all_ok'] and not es['round']['at_grid_end'] and not es['exact']['at_grid_end'] and len(arms) == len(ARMS)
    if 'random-ctrl_a' in P1:
        q = P1['random-ctrl_a']
        cA, cS, dAS, dAA = q['A_exact'], q['S_exact'], q['A_exact-S_exact'], q['A_exact-A_round']
        band = 0.25 * abs(cA['diff'])
        side = np.sign(cA['diff'])
        s_excl_same = (cS['ci95'][0] > 0) if side > 0 else (cS['ci95'][1] < 0)
        s_inside = (cS['ci95'][0] >= -band) and (cS['ci95'][1] <= band)
        s_opposite = (cS['diff'] * side < 0) and ((cS['ci95'][1] < 0) if side > 0 else (cS['ci95'][0] > 0))
        dAS_excl = (dAS['ci95'][0] > 0) if side > 0 else (dAS['ci95'][1] < 0)
        label = ('optimizer_driven' if dAS_excl and (s_inside or s_opposite) else
                 'data_driven' if s_excl_same and not (dAS['ci95'][0] > 0 or dAS['ci95'][1] < 0) else
                 'partial' if s_excl_same else 'undetermined')
        out['interpretation'] = {'eligible': bool(ok), 'label': label if ok else 'withheld', 'label_if_eligible': label,
                                 'rounding_driven_adam': bool(dAA['ci95'][0] > 0 or dAA['ci95'][1] < 0), 'equivalence_band': band,
                                 'scope': 'fixed data groups random vs ctrl_a (composition differs beyond reasoning length); H4, not loop rate'}
    res_txt = [f"sgd-adam-step analysis  {out['at']}", f"arms {arms} missing {missing}", f"validity all_ok={v['all_ok']}"]
    for k in ['V1', 'V2', 'V3', 'V4', 'V5']:
        for a, x in v[k].items():
            res_txt.append(f"  {k} {a}: " + ', '.join(f'{kk}={vv:.4g}' if isinstance(vv, float) else f'{kk}={vv}' for kk, vv in x.items()))
    for kind, e in out['eta_star'].items():
        res_txt.append(f"eta*_{kind}={e['eta_star']} (grid end {e['at_grid_end']}); M_A={e['M_A']:.4g}, M_S={ {k: round(x, 4) for k, x in e['M_S'].items()} }; "
                       f"norm-matched {e['reference_norm_matched']}, train-loss-matched {e['reference_train_loss_matched']}")
    res_txt.append('arm         loopA   P_haz     P_old   <g,gH4>   dH4: A_LF  A_round A_exact S_round S_exact')
    for a, t in table.items():
        res_txt.append(f"{a:11s} {t['loop_rate_adam']:.3f} {t['P_hazard']:9.1f} {t['P_old']:7.3f} {t['g_dot_gradH4']:9.3g}   "
                       f"{t['dH4_A_LF']:7.3f} {t['dH4_A_round']:7.3f} {t['dH4_A_exact']:7.3f} {t['dH4_S_round']:7.3f} {t['dH4_S_exact']:7.3f}")
    for c, x in P1.items():
        res_txt.append(f"P1 {c}: " + '; '.join(f"{f} {y['diff']:.3f} [{y['ci95'][0]:.3f},{y['ci95'][1]:.3f}]" for f, y in x.items()))
    res_txt.append('matched-M ' + json.dumps({k: {c: x for c, x in d.items() if c.startswith('C_')} for k, d in out['matched_M'].items()}))
    for f, x in P2.items():
        res_txt.append(f"P2 {f}: " + ', '.join(f'{k}={y:.3f}' for k, y in x.items()))
    res_txt.append('P3 ' + json.dumps(P3))
    res_txt.append('P4 ' + json.dumps(P4))
    for kind, x in dose.items():
        for e, y in x.items():
            res_txt.append(f"dose {kind} eta={e}: " + ', '.join(f'{k}={vv:.3f}' for k, vv in y.items()))
    if 'interpretation' in out:
        res_txt.append('interpretation ' + json.dumps(out['interpretation']))
    out_txt = '\n'.join(res_txt)
    put(d / 'result.json', out)
    (d / 'result.txt').write_text(out_txt + '\n')
    print(out_txt)


if __name__ == '__main__':
    main()
