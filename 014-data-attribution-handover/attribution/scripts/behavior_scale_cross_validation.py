"""Does a training shortlist from other benchmark tasks predict the held-out task?"""
import argparse
import numpy as np
from common import get,put,run_path

def tail(order,source,n=12):
    found=[];seen=set()
    for i in order:
        row=source[i]
        if row not in seen:
            found.append(i);seen.add(row)
        if len(found)==n:break
    return found

def check(stage):
    dest=run_path(stage)
    with np.load(dest/'scores.npz',allow_pickle=False) as pack:
        names=pack['query_id'].tolist();mat=pack['lorif'];ids=pack['turn_index'].tolist()
    labels={}
    import json
    with (run_path('behavior-scale-retrieval')/'corpus-labels.jsonl').open() as src:
        for line in src:
            r=json.loads(line);labels[r['turn']]=r['published_row']
    source=[labels[k] for k in ids]
    ag=get(dest/'scope-plan.json')['aggregates']
    plan=get(dest/'query-plan.json')
    contrasts={x['id']:x for x in plan['contrasts']}
    meta={q['id']:q for q in plan['queries']}
    per={}
    for g in ag:
        c=contrasts[g['source_contrast']]
        if '__loo_' not in c['id']:continue
        family,held=c['id'].split('__loo_',1)
        key=g['scope']+'__'+family+'__mean'
        if key not in names:continue
        full=contrasts[family+'__mean']; nt=len(full['tasks'])
        if set(full['tasks'])-set(c['tasks'])!={held}:continue
        for q in meta:
            residual=nt*full['weights'].get(q,0)-(nt-1)*c['weights'].get(q,0)
            if meta[q]['task']!=held:assert abs(residual)<1e-8
        x=mat[names.index(g['id'])];y=nt*mat[names.index(key)]-(nt-1)*x
        order=np.argsort(-x);a=tail(order,source);b=tail(order[::-1],source)
        ranks=np.empty(len(ids));ranks[np.argsort(y)]=np.arange(len(ids))/(len(ids)-1)
        diff=float(np.mean(ranks[a])-np.mean(ranks[b]))
        per[g['id']]={'scope':g['scope'],'family':family,'held_out':held,
           'fit_tasks':c['tasks'],'heldout_top_mean_percentile':float(np.mean(ranks[a])),
           'heldout_bottom_mean_percentile':float(np.mean(ranks[b])),'gap':diff,
           'top_ids':[ids[i] for i in a],'bottom_ids':[ids[i] for i in b]}
    summary={}
    for family,scope in sorted({(x['family'],x['scope']) for x in per.values()}):
        vals=[x['gap'] for x in per.values() if (x['family'],x['scope'])==(family,scope)]
        summary[family+'/'+scope]={'tasks':len(vals),'positive_gaps':sum(v>0 for v in vals),
                'median_gap':float(np.median(vals)),'min':min(vals),'max':max(vals)}
    put(dest/'task-heldout-selection.json', {'definition':'Fit shortlist without a benchmark task, use its independent gradient alone to rank the same training examples. Gap is high minus low average empirical percentile (0-1).',
        'splits':per,'summary':summary})
    return summary

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',nargs='?',default='behavior-scale-format-attribution')
    args=parser.parse_args()
    print(check(args.stage),flush=True)
