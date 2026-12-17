"""Descriptive cross-query correlation on existing training scores; no model calls."""
import ast,json,statistics,struct,zipfile
import math
from common import get,put,run_path,now

def strings_or_matrix(path,desired):
    with zipfile.ZipFile(path) as z:
        def header(stream):
            prefix=stream.read(8);w=2 if prefix[6]==1 else 4
            return ast.literal_eval(stream.read(int.from_bytes(stream.read(w),'little')).decode().strip())
        with z.open('query_id.npy') as f:
            h=header(f);b=f.read();w=4*int(h['descr'][2:]);names=[b[i:i+w].decode('utf-32-le').rstrip('\0') for i in range(0,len(b),w)]
        cols={}
        for name in desired:
            with z.open('lorif.npy') as f:
                h=header(f);n=h['shape'][1];assert h['descr']=='<f8'
                f.seek(f.tell()+8*n*names.index(name))
                cols[name]=[v[0] for v in struct.iter_unpack('<d',f.read(8*n))]
        index='turn_index.npy' if 'turn_index.npy' in z.namelist() else 'trajectory_index.npy'
        with z.open(index) as f:
            h=header(f);assert h['descr']=='<i8'
            ids=[v[0] for v in struct.iter_unpack('<q',f.read())]
        return ids,cols

def summary(x,y,ids,fit,test):
    xx=[x[i] for i in fit];yy=[y[i] for i in fit]
    b=statistics.covariance(xx,yy)/statistics.variance(xx);a=statistics.mean(yy)-b*statistics.mean(xx)
    yy=[y[i] for i in test];xx=[x[i] for i in test]
    resid=[v-a-b*u for u,v in zip(xx,yy)]
    center=statistics.mean(yy)
    sst=sum((v-center)**2 for v in yy)
    return {'n_fit':len(fit),'n_test':len(test),'pearson_test':statistics.correlation(xx,yy),
            'fit_slope':b,'r2_test':1-sum(v*v for v in resid)/sst,
            'pearson_all':statistics.correlation(x,y)}

def main():
    d=run_path('behavior-scale-comparison')
    rows={}
    old_h=run_path('tbv2-completion-attribution')
    with (run_path('prepare')/'turns.jsonl').open() as s:
        needed={i for q in get(old_h/'index-snapshot.json')['shards'] for i in range(q['start'],q['end'])}
        for l in s:
            t=json.loads(l)
            if t['index'] in needed:rows[t['index']]=t['row']
            if len(rows)==len(needed):break
    sources=set(rows.values());results={}
    for gpu,old,new,pref in [('h200',old_h,run_path('behavior-scale-format-attribution'),''),
                             ('b300',run_path('tbv2-completion-b300-attribution'),run_path('behavior-scale-b300'),'paired/')]:
        cols=[pref+k for k in ('csv-premature-original','csv-check-unique-emails','same_prefix_csv_premature_minus_corrective','log-summary--s03')]
        ids,old_scores=strings_or_matrix(old/'scores.npz',cols)
        predictors=[s+'__python_heredoc__mean' for s in ['full','visible','edge','local','action']]
        new_ids,new_scores=strings_or_matrix(new/'scores.npz',predictors)
        assert ids==new_ids
        fit=[j for j,i in enumerate(ids) if (rows[i]%4!=0 if gpu=='h200' else i in sources)]
        fit_set=set(fit)
        test=[j for j in range(len(ids)) if j not in fit_set]
        results[gpu]={col:{scope:summary(x,y,ids,fit,test) for scope,x in new_scores.items()} for col,y in old_scores.items()}
    put(d/'previous-completion-vs-tool-style.json',{'at':now(),'results':results,
         'heldout':'H200 deterministic source-row mod-4 split; B300 fit on the 976 H200-source trajectories, evaluated on 8461 others. Descriptive post-hoc associations, no implication of a causal fraction.'})
    for gpu,data in results.items():
        for k,v in data.items():print(gpu,k,v['action__python_heredoc__mean'])
if __name__=='__main__':main()
