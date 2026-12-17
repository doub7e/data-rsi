"""Record a finished loop-attribution rescoring run on the board (metrics, artifacts, terminal state).

    loop_attr_record.py <run>

Needs runs/<run>/scores-b300.json, analysis-b300-loop.json (loop_analysis.py) and ranking-comparison.json
(loop_rank_compare.py).  Top-level metrics are the full-scope numbers; everything else stays in those files.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import get, now, put, run_path  # noqa: E402


def at(d, k):
    """JSON turns integer keys into strings."""
    return d[str(k)]


def main(run):
    d = run_path(run)
    sc, an, cmp = get(d / 'scores-b300.json'), get(d / 'analysis-b300-loop.json'), get(d / 'ranking-comparison.json')
    f, c = an['scopes']['full'], cmp['scopes']['full']
    e = f['eval']
    extra_artifacts = []
    m = {'index_rows': sc['index_size'], 'query_score_rows': sc['rows'],
         'loop_positive_rows': int(round(e['loop']['base_rate'] * sc['index_size'])),
         'loop_auroc': e['loop']['auroc'], 'loop_auroc_length_stratified': e['loop']['auroc_length_stratified'],
         'loop_auroc_within_think10k': e['loop']['auroc_within_think10k'],
         'loop_p_at_20': at(e['loop']['precision_at'], 20), 'loop_p_at_100': at(e['loop']['precision_at'], 100),
         'think_max_baseline_loop_auroc': an['baselines']['think_max_chars']['loop']['auroc'],
         'typeerror_auroc': e['result_typeerror']['auroc'],
         'split_half_spearman': f['split_half']['spearman'], 'split_half_top20_overlap': f['split_half']['top20_overlap'],
         'shuffle_null_loop_auroc_p': f['shuffle_null_loop_auroc']['p_value'],
         'spearman_vs_loop_attr_common_rows': c['spearman_new_vs_base'],
         'top20_overlap_vs_loop_attr': at(c['top_overlap'], 20), 'top100_overlap_vs_loop_attr': at(c['top_overlap'], 100),
         'truncated_rows_share_top20': at(c['affected_share_top']['new'], 20),
         'damping_ratio_median': sc['damping_ratio_over_base']['median']}
    if 'reference_check' in sc:
        m['reference_check_max_rel_diff'] = sc['reference_check']['max_abs_diff_over_max_abs']
        m['reference_check_min_row_corr'] = sc['reference_check']['min_row_correlation']
    for score in ('relatif', 'relatif_theta'):  # RelatIF variants, when the job computed them
        fa, fc = d / f'analysis-b300-loop-{score}.json', d / f'ranking-comparison-{score}.json'
        if not (fa.exists() and fc.exists()):
            continue
        fr, cr = get(fa)['scopes']['full'], get(fc)['scopes']['full']
        er = fr['eval']
        m.update({f'{score}_loop_auroc': er['loop']['auroc'],
                  f'{score}_loop_auroc_length_stratified': er['loop']['auroc_length_stratified'],
                  f'{score}_loop_p_at_20': at(er['loop']['precision_at'], 20),
                  f'{score}_loop_p_at_100': at(er['loop']['precision_at'], 100),
                  f'{score}_typeerror_auroc': er['result_typeerror']['auroc'],
                  f'{score}_split_half_spearman': fr['split_half']['spearman'],
                  f'{score}_shuffle_null_loop_auroc_p': fr['shuffle_null_loop_auroc']['p_value'],
                  f'{score}_spearman_with_exact': cr['spearman_with_same_run_exact'],
                  f'{score}_top20_overlap_vs_loop_attr': at(cr['top_overlap'], 20),
                  f'{score}_truncated_rows_share_top20': at(cr['affected_share_top']['new'], 20)})
        extra_artifacts.extend([(f'检索分析（{score}）', f'runs/{run}/analysis-b300-loop-{score}.json'),
                                (f'与原排名的对比（{score}）', f'runs/{run}/ranking-comparison-{score}.json')])
    r = get(d / 'run.json')
    r['metrics'] = m
    have = {a['path'] for a in r.get('artifacts', [])}
    for label, path in [('检索分析（AUROC/precision@k/split-half/null）', f'runs/{run}/analysis-b300-loop.json'),
                        ('与原排名（runs/loop-attr）的对比', f'runs/{run}/ranking-comparison.json'),
                        ('打分记录（damping、求解残差、参考复现核对）', f'runs/{run}/scores-b300.json'),
                        ('对比分数（full scope，与 scores-b300.npz index_ids 对齐）', f'runs/{run}/contrast-b300-loop-full.npy'),
                        ('逐样本分数', f'runs/{run}/scores-b300.npz')] + extra_artifacts:
        if path not in have:
            r.setdefault('artifacts', []).append({'label': label, 'path': path})
    r['status'] = 'succeeded'
    r['finished_at'] = now()
    put(d / 'run.json', r)
    put(d / 'state.json', {'state': 'succeeded', 'stage': 'analysed', 'updated_at': now(), 'finished_at': r['finished_at']})
    print('RECORDED', run, m)


if __name__ == '__main__':
    main(sys.argv[1])
