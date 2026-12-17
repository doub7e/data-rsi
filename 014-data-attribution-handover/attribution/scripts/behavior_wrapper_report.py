"""Summarize within-turn wrapper swaps with calibration and score-blind controls."""
from collections import Counter,defaultdict
import math
from statistics import mean,median
from common import get,put,run_path

RUN='behavior-wrapper-intervention'
D=run_path(RUN)
Q='action__python_heredoc__mean'


def report():
    data=get(D/'scores.json')
    source=get(D/'cases.json')
    totals=defaultdict(dict)
    for name in data['directions']:
        allrows=[r for r in data['scores'] if r['query']==name]
        for sub in ('all','named_prior_case','ranked_heredoc','ranked_inline',
                    'score_blind_length_match','blind_original_heredoc','blind_original_inline'):
            rows=allrows if sub=='all' else [r for r in allrows if r['group']==sub]
            if sub.startswith('blind_original_'):
                rows=[r for r in allrows if r['group']=='score_blind_length_match' and r['original_style']==sub.split('_')[-1]]
            if not rows:continue
            delta=[r['rank4_lorif_heredoc_minus_inline'] for r in rows]
            dense=[r['dense_lorif_heredoc_minus_inline'] for r in rows]
            dot=[r['rank4_dot_heredoc_minus_inline'] for r in rows]
            record={'n':len(rows),'rank4_median':median(delta),'rank4_positive':sum(v>0 for v in delta),
                'dense_median':median(dense),'dense_positive':sum(v>0 for v in dense),
                'dot_median':median(dot),'dot_positive':sum(v>0 for v in dot),
                'compression_agreement_count':sum((a>0)==(b>0) for a,b in zip(dense,delta)),
                'max_original_abs_calibration_error':max(abs(r['rank4_lorif_original']-r['stored_lorif']) for r in rows),
                'max_index_abs_score_reproduction_error':max(abs(r['stored_lorif']-r['historical_lorif']) for r in rows)}
            if all('heredoc_minus_inline_percentile_points' in r for r in rows):
                record.update(median_percentile_shift=median(r['heredoc_minus_inline_percentile_points'] for r in rows),
                              median_delta_in_score_sd=median(r['rank4_lorif_delta_in_population_sd'] for r in rows))
            totals[name][sub]=record
    put(D/'paired-summary.json',totals)
    return totals


if __name__=='__main__':
    import json
    print(json.dumps(report(),indent=2))
