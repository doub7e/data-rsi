"""Evaluate all frozen query directions on exact file-writing opportunities."""
import json
from pathlib import Path
import numpy as np
from common import get,put,run_path
from behavior_scale_python_specificity import summary

G=run_path('outcome-quote-gold')
D=run_path('outcome-quote-support-retrieval')
def read(path):
    with path.open() as reader:
        for line in reader:yield json.loads(line)

def main(stage):
    b=stage.endswith('b300')
    metadata={r['turn']:r for r in read(run_path('behavior-scale-all-draws-retrieval')/'corpus-labels.jsonl')}
    table={r['published_row'] if b else r['turn']:r
           for r in read(G/('trajectories.jsonl' if b else 'training-units.jsonl')) if b or r['h200']}
    with np.load(run_path(stage)/'scores.npz',allow_pickle=False) as f:
        ids=f['trajectory_index' if b else 'turn_index'].tolist();names=f['query_id'].tolist()
        arrays={n:f['lorif'][j] for j,n in enumerate(names)}
        arrays['unpreconditioned_primary']=f['dot'][names.index('action__sensitivity__mean')]
    assert len(table)==len(ids)==len(set(ids))
    rows=[table[n] for n in ids]
    col=lambda k:np.array([r.get(k,0) for r in rows])
    idslist=ids
    src=col('published_row')
    length=np.log(np.maximum(1,np.array([[x['turns'],x.get('accepted_turns',0)+1] for x in rows] if b else
                       [[metadata[n]['target_tokens'],metadata[n]['window_tokens']] for n in ids])))
    all_yes=col('sensitive_quoted')>0; all_no=col('sensitive_bare')>0
    neutral_yes=col('neutral_quoted')>0;neutral_no=col('neutral_bare')>0
    sq=col('shell_sensitive_quoted')>0;sb=col('shell_sensitive_bare')>0
    exposures=col('file_writes')
    pools={'all':np.ones(len(rows),dtype=bool)}
    if b:pools['outside_h200']=~col('h200_source').astype(bool);assert pools['outside_h200'].sum()==8461
    arrays['surface_quoted_minus_bare']=col('quoted')-col('bare')
    # Special questions avoid assigning a gradient rank to an identically zero control.
    zero={k:float(abs(v).max()) for k,v in arrays.items() if k.startswith('local__interaction')}
    out={}
    for pool,mask in pools.items():
        res={}
        for n,v in arrays.items():
            if n in zero and zero[n]<1e-6:continue
            queries={}
            for group,labels,eligible in [
              ('global',all_yes,mask),('same_sensitive_opportunity',all_yes,mask&(all_yes^all_no)),
              ('neutral_quoted_vs_bare',neutral_yes,mask&(neutral_yes^neutral_no)),
              ('same_quoted_style_sensitive_vs_neutral',all_yes,mask&(all_yes^neutral_yes)&(col('bare')==0)),
              ('shell_sensitive_exclusive',sq,mask&(sq^sb))]:
                if eligible.sum()==0:continue
                vals=summary(v,labels,src,length,idslist,eligible)
                if not isinstance(vals,dict):raise ValueError(n)
                indices=np.flatnonzero(eligible);order=indices[np.argsort(-v[indices],kind='stable')]
                vals['raw_top_ids']=[ids[i] for i in order[:12]];vals['raw_top_positive']=int(labels[order[:12]].sum())
                vals['raw_bottom_ids']=[ids[i] for i in order[-12:][::-1]]
                queries[group]=vals
            res[n]=queries
        out[pool]=res
    put(D/(stage+'.json'),{'results':out,'zero_control_max':zero,'definitions':'Observed accepted file writes; mixed directional opportunities excluded from conditional comparison. Whole trajectories can contain both styles.'})
    for pool,t in out.items():
        for n in ['action__sensitivity__mean','local__observed__mean','action__alternative__mean','action__interaction__mean']:
            if n not in t:continue
            v=t[n];print(pool,n,[(k,s['known'],s.get('positive'),s.get('auc'),s.get('top_positive'),s.get('bottom_positive')) for k,s in v.items()])
if __name__=='__main__':
    import sys
    main(sys.argv[1])

