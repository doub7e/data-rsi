"""Evaluate frozen field queries on source-disjoint and operation-matched controls."""
import json
import numpy as np
from common import ROOT,get,put,run_path
from behavior_scale_python_specificity import auc

D=run_path('outcome-field-selection-retrieval')
def read_rows(path):
    return [json.loads(line) for line in path.open()]

def evaluate(stage):
    is_b=stage.endswith('-b300')
    data=read_rows(D/('trajectory-labels.jsonl' if is_b else 'turn-labels.jsonl'))
    ledger={r['id']:r for r in data}
    excluded={r['row'] for r in read_rows(D/'turn-labels.jsonl')}
    with np.load(run_path(stage)/'scores.npz',allow_pickle=False) as f:
        ids=f['trajectory_index' if is_b else 'turn_index'].tolist()
        assert set(ids)==set(ledger)
        keys=f['query_id'].tolist();scores=f['lorif'];dots=f['dot']
    rows=[ledger[i] for i in ids]
    tables={}
    for pool,ixs in [('all',np.arange(len(rows)))]+([('outside_h200',np.array([j for j,r in enumerate(rows) if r['row'] not in excluded]))] if is_b else []):
        assert pool!='outside_h200' or len(ixs)==8461
        src=np.array([r['row'] for r in rows])
        last=np.array([r['last']>0 for r in rows]);first=np.array([r['first']>0 for r in rows])
        lex=np.array([r['lex_last']-r['lex_first'] for r in rows])
        opportunity=np.array([r['index_last'] or r['index_first'] for r in rows],dtype=bool)
        length=np.array([r.get('length',r.get('turns',1)) for r in rows]);lx=np.log1p(length)
        poolout={}
        for key,v in [(key,scores[i]) for i,key in enumerate(keys)]+[('lexical_action_count',lex),('raw_dot_primary',dots[keys.index('action__natural__mean')])]:
            results={}
            for label,eligible in [('global',ixs),('exclusive_operation',ixs[(last^first)[ixs]]),('generic_index',ixs[opportunity[ixs]])]:
                positives=last[eligible];order=eligible[np.argsort(-v[eligible],kind='stable')]
                def unique(seq):
                    seen=set();picked=[]
                    for idx in seq:
                        if src[idx] in seen:continue
                        picked.append(int(idx));seen.add(src[idx])
                        if len(picked)==12:break
                    return picked
                high=unique(order);low=unique(order[::-1])
                banned=set(src[high])|set(src[low])
                candidates=np.array([i for i in eligible if src[i] not in banned],dtype=int)
                rng=np.random.default_rng(3109)
                nearest=[candidates[np.argsort(abs(lx[candidates]-lx[idx]),kind='stable')[:100]] for idx in high]
                draws=[]
                for rep in range(100):
                    selected=[];seen=set()
                    for options in nearest:
                        ok=[j for j in options if src[j] not in seen]
                        if not ok:break
                        x=rng.choice(ok);selected.append(x);seen.add(src[x])
                    if selected and len(selected)==len(high):draws.append(int(last[selected].sum()))
                def view(order):
                    return [{'id':ids[j],'row':int(src[j]),'score':float(v[j]),'last':int(last[j]),'first':int(first[j])} for j in order]
                results[label]={'n':len(eligible),'positive':int(positives.sum()),'auc':auc(v[eligible],positives),
                                'top':view(high),'bottom':view(low),'raw_top':view(order[:12]),
                                'matched_top_mean':float(np.mean(draws)) if draws else None,
                                'matched_trials':len(draws)}
            poolout[key]=results
        tables[pool]=poolout
    put(D/(stage+'.json'),tables)
    key='action__natural__mean'
    for k,rr in tables.items():
        print(k,[(m,v['n'],v['positive'],v['auc'],sum(x['last'] for x in v['top']),sum(x['last'] for x in v['bottom'])) for m,v in rr[key].items()])
if __name__=='__main__':
    import sys
    evaluate(sys.argv[1])

