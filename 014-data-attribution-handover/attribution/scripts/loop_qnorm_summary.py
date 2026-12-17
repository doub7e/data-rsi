"""Collect the query-normalised loop analyses (loop_analysis.py --qnorm unit) next to their unnormalised versions.

    loop_qnorm_summary.py   -> runs/loop-attr-qnorm/summary.json (+ state)

Variants: (run, hw, score).  Primary, fixed before this analysis was run: loop-attr-32k / b300 / exact, scope full.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import get, now, put, run_path, state  # noqa: E402

RUN = 'loop-attr-qnorm'
VARIANTS = [('loop-attr-32k', 'b300', 'exact', 'primary: 32K-patched trajectory index'),
            ('loop-attr-32k', 'b300', 'relatif', '32K index, l-RelatIF'),
            ('loop-attr-reliable', 'b300', 'exact', '7,558 untruncated rows only'),
            ('loop-attr', 'b300', 'exact', 'original index (untrained turns included)'),
            ('loop-attr-h200', 'h200', 'exact', 'H200 assistant-turn index, first 972 rows')]


def pick(an, scope='full'):
    r = an['scopes'][scope]
    e = r['eval']
    out = {}
    for lab in ('loop', 'prose_loop', 'loop_strict', 'think20k', 'result_typeerror'):
        if lab in e:
            out[lab] = {'auroc': e[lab]['auroc'], 'auroc_length_stratified': e[lab]['auroc_length_stratified'],
                        'auroc_within_think10k': e[lab]['auroc_within_think10k'],
                        'p_at_20': e[lab]['precision_at']['20'], 'p_at_100': e[lab]['precision_at']['100'],
                        'base_rate': e[lab]['base_rate']}
    out['split_half'] = r['split_half']
    out['shuffle_null_loop_auroc'] = r['shuffle_null_loop_auroc']
    out['top20'] = r['top20']
    return out


def main():
    rows = []
    for run, hw, score, note in VARIANTS:
        sfx = '' if score == 'exact' else f'-{score}'
        base = get(run_path(run) / f'analysis-{hw}-loop{sfx}.json')
        qn = get(run_path(run) / f'analysis-{hw}-loop{sfx}-qnorm.json')
        rows.append({'run': run, 'hw': hw, 'score': score, 'note': note, 'index_size': qn.get('index_size'),
                     'unnormalised': {s: pick(base, s) for s in ('full', 'think')},
                     'qnorm': {s: pick(qn, s) for s in ('full', 'think')}})
    p = rows[0]['qnorm']['full']
    m = {'loop_auroc': p['loop']['auroc'], 'loop_auroc_length_stratified': p['loop']['auroc_length_stratified'],
         'loop_auroc_within_think10k': p['loop']['auroc_within_think10k'], 'loop_p_at_20': p['loop']['p_at_20'],
         'loop_p_at_100': p['loop']['p_at_100'], 'shuffle_null_loop_auroc_p': p['shuffle_null_loop_auroc']['p_value'],
         'split_half_spearman': p['split_half']['spearman'], 'split_half_top20_overlap': p['split_half']['top20_overlap'],
         'unnormalised_loop_auroc': rows[0]['unnormalised']['full']['loop']['auroc'],
         'unnormalised_loop_auroc_length_stratified': rows[0]['unnormalised']['full']['loop']['auroc_length_stratified']}
    for r in rows[1:]:
        k = f"{r['run']}_{r['score']}".replace('-', '_')
        m[f'{k}_qnorm_loop_auroc'] = r['qnorm']['full']['loop']['auroc']
        m[f'{k}_qnorm_loop_auroc_length_stratified'] = r['qnorm']['full']['loop']['auroc_length_stratified']
    put(run_path(RUN) / 'summary.json', {'at': now(), 'definition': __doc__, 'metrics': m, 'variants': rows})
    state(RUN, 'running', 'summarised', summarised_at=now())
    for r in rows:
        u, q = r['unnormalised']['full']['loop'], r['qnorm']['full']['loop']
        print(f"{r['run']:20s} {r['score']:8s} AUROC {u['auroc']:.3f} -> {q['auroc']:.3f} | len-strat {u['auroc_length_stratified']:.3f} -> "
              f"{q['auroc_length_stratified']:.3f} | P@20 {u['p_at_20']:.2f} -> {q['p_at_20']:.2f} | null p "
              f"{r['unnormalised']['full']['shuffle_null_loop_auroc']['p_value']:.3f} -> {r['qnorm']['full']['shuffle_null_loop_auroc']['p_value']:.3f}")


if __name__ == '__main__':
    main()
