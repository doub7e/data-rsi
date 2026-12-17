"""Finish rankings from all saved B300 GPU blocks, independent of SciPy."""
import sys
from common import ROOT,now,get,put,run_path,sha,state
from lorif_b300_exact_calibration import R,D,QS,extract_heads,render

def metrics(x,y):
    import numpy as np
    def ranks(v):
        _,inv,counts=np.unique(v,return_inverse=True,return_counts=True)
        return (counts.cumsum()-(counts-1)/2)[inv]
    x=np.asarray(x);y=np.asarray(y)
    out={'spearman':float(np.corrcoef(ranks(x),ranks(y))[0,1]),'pearson':float(np.corrcoef(x,y)[0,1]),
        'relative_l2':float(np.linalg.norm(x-y)/np.linalg.norm(y)),'max_abs':float(np.max(abs(x-y)))}
    for k in [10,20,100]:
        for side,sign in [('top',-1),('bottom',1)]:
            a=np.argsort(sign*x,kind='stable')[:k];b=np.argsort(sign*y,kind='stable')[:k]
            out[side+str(k)+'_common']=len(set(a)&set(b))
            if k==10:out[side+'_first_reference_rank']=1+int(np.sum(sign*y<sign*y[a[0]]))
    return out

def main():
    import numpy as np
    state(R,'running','read_252_archived_b300_layer_scores_on_cpu')
    idx=run_path('trajectory-index')/'factors';man=get(idx/'manifest.json')
    with np.load(D/'full-rankings.npz',allow_pickle=False) as f:
        a=f['rank128'];b=f['exact'];ref=f['historical']
        assert f['source_row'].tolist()==list(range(9437)) and f['query_id'].tolist()==[k for _,_,k in QS]
    checkpoint=D/'blocks/252.npz';marker=get(checkpoint.with_suffix('.json'))
    assert marker['end']==252 and marker['sha256']==sha(checkpoint)
    with np.load(checkpoint,allow_pickle=False) as f:assert np.array_equal(f['rank128'],a) and np.array_equal(f['exact'],b)
    assert np.isfinite(a).all() and np.isfinite(b).all()
    rank={};proof={}
    for j,(label,src,k) in enumerate(QS):
        loc=run_path(src);runtime=get(loc/'query-runtime.json')
        with np.load(loc/'scores.npz',allow_pickle=False) as f:
            assert np.array_equal(f['lorif'][f['query_id'].tolist().index(k)],ref[j])
        rank[label]={'replay':metrics(a[j],ref[j]),'comparison':metrics(a[j],b[j])}
        assert rank[label]['replay']['relative_l2']<.002
        proof[src]={'model_revision':runtime['identity']['model_revision'],'profile':runtime['identity']['profile_id'],
                    'query_gradient_sha256':runtime['gradient_file_sha256'],'archived_score_file_sha256':sha(loc/'scores.npz')}
    t=marker['times'];assert len(t)==252
    costs={'exact_seconds':sum(v['direct_sec'] for v in t),'rank128_seconds':sum(v['rank128_sec'] for v in t),
           'exact_seconds_without_first_warmup_layer':sum(v['direct_sec'] for v in t[1:]),
           'rank128_seconds_without_first_warmup_layer':sum(v['rank128_sec'] for v in t[1:]),
           'max_relative_linear_solve_residual':max(v['solve_relative_residual'] for v in t),
           'max_relative_damping_vs_trace':max(v['lambda_relative_error'] for v in t)}
    assert costs['max_relative_linear_solve_residual']<1.e-7
    put(D/'metrics.json',{'queries':rank,'costs':costs,'per_layer':t,'source_fingerprints':proof,
       'note':'First GPU job completed all 252 layers and raw scores, then lacked scipy during final statistics. This CPU readback uses checked archived scores; initial loading and peak allocator timings were not written before exit.'})
    led={}
    for sh in man['shards']:
        p=idx/sh['file'];raw=get(p.with_suffix('.json'));assert raw['sha256']==sh['sha256']
        for r in raw['records']:led[r['row']]={'end':r['replay_tokens'],'start':r['replay_tokens']-r['target_tokens']}
    extract_heads(a,b,led);render()
if __name__=='__main__':main()

