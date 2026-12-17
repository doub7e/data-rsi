"""Compare two frozen H200 weighting schemes on the same retained training turns."""
import json
from common import get, put, run_path
from behavior_scale_confound import strings_or_matrix

SMALL = 'behavior-scale-format-attribution'
LARGE = 'behavior-scale-all-draws-attribution'
FAMILIES = {
    'hard_rejection': 'repeated_rejection_after_rejection',
    'warning_vs_strict': 'accepted_warning',
    'python_heredoc': 'python_heredoc',
}
SCOPES = ('full', 'local', 'action')


def describe_query(report, key, phenotype):
    metrics = report['queries'][key]['lorif']
    groups = {group:metrics[group]['statistics'][phenotype]
              for group in ('top','bottom','random')}
    return {'auroc':metrics['auc_high_score_positive'][phenotype], 'groups':groups}


def main():
    controls = get(run_path('behavior-scale-retrieval')/'rank-review.json')
    expanded = get(run_path('behavior-scale-all-draws-retrieval')/'rank-review.json')
    if controls['indexed_turns'] != expanded['indexed_turns'] or controls['background'] != expanded['background']:
        raise ValueError('The weighting schemes use different training opportunity sets')
    plan = get(run_path(LARGE)/'query-plan.json')
    summary = {}
    for family, phenotype in FAMILIES.items():
        groups = list(plan['families'][family]['contexts'].values())
        query_stats = {}
        for scope in SCOPES:
            key = f'{scope}__{family}__mean'
            query_stats[scope] = {'paired':describe_query(controls,key,phenotype),
                                  'all':describe_query(expanded,key,phenotype)}
        summary[family] = {'contexts':len(groups),
                           'tasks':len({g['task'] for g in groups}),
                           'positive_responses':sum(len(g['positive']) for g in groups),
                           'negative_responses':sum(len(g['negative']) for g in groups),
                           'queries':query_stats}
    sample_curves = get(run_path(LARGE)/'sample-size-curves.json')
    fixed_panels = {}
    for key, row in sample_curves['curves'].items():
        family, scope, _, _ = key.split('/')
        group = fixed_panels.setdefault(f'{family}/{scope}', [])
        group.append(row)
    # Keep the largest cohort-supported m series and report its actual coverage.
    selected = {}
    for group, entries in fixed_panels.items():
        largest = max(v['max_m'] for v in entries)
        bank = sorted((v for v in entries if v['max_m']==largest),key=lambda v:v['m'])
        selected[group] = {'tasks':bank[0]['tasks'],'contexts':bank[0]['contexts'],
                           'points':[{k:v[k] for k in ('m','median','p10','p90')} for v in bank]}
    focal = 'full__hard_rejection__mean'
    new_ids, columns = strings_or_matrix(run_path(LARGE)/'scores.npz',[focal])
    old_ids, old_columns = strings_or_matrix(run_path(SMALL)/'scores.npz',[focal])
    assert old_ids == new_ids
    idx = new_ids.index(8981)
    with (run_path('behavior-scale-all-draws-retrieval')/'corpus-labels.jsonl').open() as reader:
        eligible = set()
        for line in reader:
            unit = json.loads(line)
            if (unit['previous_feedback_status']=='parser_rejected'
                    and unit['feedback_status'] in ('accepted_warning','accepted_clean','parser_rejected')):
                eligible.add(unit['turn'])
    positions = [i for i,turn in enumerate(new_ids) if turn in eligible]
    assert len(positions)==len(eligible) and 8981 in eligible
    percent = {}
    for name, col in [('paired',old_columns[focal]),('all',columns[focal])]:
        percent[name] = {'rank':1+sum(s>col[idx] for s in col),
                         'score':col[idx], 'n':len(col),
                         'eligible_n':len(eligible),'eligible_rank':1+sum(col[i]>col[idx] for i in positions)}
    put(run_path('behavior-scale-comparison')/'paired-vs-expanded.json', {
        'weighting':'Equal class mass per prefix, equal eligible prefixes per task, equal tasks.',
        'n_distinct_responses':len(plan['queries']),'retrieval':summary,
        'split_half_fixed_panels':selected,'full_rejection_turn_8981':percent,
        'inference':'Curves resample two disjoint sets of responses on the same fixed prefixes. '
                    'They do not replace the independent-task tests.'})


if __name__=='__main__':
    main()
