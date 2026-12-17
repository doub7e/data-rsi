"""Gate before a new causal test: loop retrieval with training-faithful labels (runs/loop-train-labels-32k).

    loop_gate_summary.py   -> runs/loop-attr-gate/summary.json

Pre-specified gate (written into runs/loop-attr-gate/run.json before the analysis ran): primary variant
loop-attr-32k / exact / qnorm / full scope / labels loop-train-labels-32k must reach length-stratified AUROC >= 0.60,
NLL-stratified AUROC >= 0.60 and label-shuffle p < 0.05.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import get, now, put, run_path, state  # noqa: E402

RUN = 'loop-attr-gate'
VARIANTS = [('loop-attr-32k', 'b300', '-qnorm-lab32k', 'PRIMARY 32K index, exact, qnorm'),
            ('loop-attr-32k', 'b300', '-lab32k', '32K index, exact, unnormalised'),
            ('loop-attr-32k', 'b300', '-relatif-qnorm-lab32k', '32K index, l-RelatIF, qnorm'),
            ('loop-attr-reliable', 'b300', '-qnorm-lab32k', '7,558 untruncated rows, qnorm'),
            ('loop-attr', 'b300', '-qnorm-lab32k', 'original index, qnorm'),
            ('loop-attr-h200', 'h200', '-qnorm-lab32k', 'H200 turn index (ids fixed), qnorm'),
            ('loop-attr-h200', 'h200', '-lab32k', 'H200 turn index (ids fixed), unnormalised')]


def brief(e):
    return {k: e[k] for k in ('auroc', 'auroc_length_stratified', 'auroc_nll_stratified', 'auroc_within_think10k',
                              'base_rate', 'median_rank_of_positives')} | {'p_at_20': e['precision_at']['20'],
                                                                           'p_at_100': e['precision_at']['100']}


def main():
    out = []
    for run, hw, sfx, note in VARIANTS:
        a = get(run_path(run) / f'analysis-{hw}-loop{sfx}.json')
        f = a['scopes']['full']
        out.append({'run': run, 'hw': hw, 'variant': sfx, 'note': note, 'index_size': a['index_size'],
                     'loop': brief(f['eval']['loop']), 'prose_loop': brief(f['eval']['prose_loop']),
                     'loop_only_side': brief(f['pos_only']['loop']), 'minus_action_side': brief(f['neg_only']['loop']),
                     'side_sd': f.get('side_sd'), 'split_half': f['split_half'],
                     'shuffle_null_loop_auroc': f['shuffle_null_loop_auroc'],
                     'baselines': {k: brief(v['loop']) for k, v in a['baselines'].items()}, 'top20': f['top20']})
    p = out[0]
    gate = {'length_stratified_auroc': p['loop']['auroc_length_stratified'], 'nll_stratified_auroc': p['loop']['auroc_nll_stratified'],
            'shuffle_p': p['shuffle_null_loop_auroc']['p_value']}
    gate['passed'] = bool(gate['length_stratified_auroc'] >= 0.6 and gate['nll_stratified_auroc'] >= 0.6 and gate['shuffle_p'] < 0.05)
    m = {'gate_passed': int(gate['passed']), 'loop_auroc': p['loop']['auroc'],
         'loop_auroc_length_stratified': gate['length_stratified_auroc'], 'loop_auroc_nll_stratified': gate['nll_stratified_auroc'],
         'loop_auroc_within_think10k': p['loop']['auroc_within_think10k'], 'loop_p_at_20': p['loop']['p_at_20'],
         'loop_p_at_100': p['loop']['p_at_100'], 'shuffle_null_p': gate['shuffle_p'], 'loop_positive_rows': round(p['loop']['base_rate'] * p['index_size']),
         'unnormalised_loop_auroc_length_stratified': out[1]['loop']['auroc_length_stratified'],
         'think_max_baseline_loop_auroc': p['baselines']['think_max_chars']['auroc'],
         'row_nll_baseline_loop_auroc': p['baselines']['row_nll']['auroc']}
    put(run_path(RUN) / 'summary.json', {'at': now(), 'definition': __doc__, 'gate': gate, 'metrics': m, 'variants': out})
    state(RUN, 'running', 'summarised', summarised_at=now())
    for v in out:
        l = v['loop']
        print(f"{v['note']:42s} AUROC {l['auroc']:.3f} len {l['auroc_length_stratified']:.3f} nll {l['auroc_nll_stratified'] if l['auroc_nll_stratified'] is None else round(l['auroc_nll_stratified'], 3)} "
              f"w10k {l['auroc_within_think10k']:.3f} P@20 {l['p_at_20']:.2f} P@100 {l['p_at_100']:.2f} null p {v['shuffle_null_loop_auroc']['p_value']:.3f} | "
              f"loop-only len {v['loop_only_side']['auroc_length_stratified']:.3f} -action len {v['minus_action_side']['auroc_length_stratified']:.3f}")
    print('GATE', gate)


if __name__ == '__main__':
    main()
