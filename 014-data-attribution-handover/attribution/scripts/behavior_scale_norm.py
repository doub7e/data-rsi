"""Post hoc magnitude sensitivity using actual stored rank-four projected gradients."""
import json,os
import numpy as np
from common import ROOT,finish,get,progress,put,run_path,state,sha
from behavior_scale_rank_review import auc,outcomes
RUN='behavior-scale-norm'
D=run_path(RUN)
def rank(x):
    vals,indices,counts=np.unique(x,return_inverse=True,return_counts=True)
    return (counts.cumsum()-(counts-1)/2)[indices]
def corr(a,b):
    if not len(a) or min(np.ptp(a),np.ptp(b))==0:return None
    return float(np.corrcoef(a,b)[0,1])
def main():
    import torch
    from safetensors import safe_open as open_t
    torch.set_num_threads(4)
    h=run_path('behavior-scale-format-attribution')
    snap=get(h/'index-snapshot.json')['shards'];folder=run_path('index')/'factors'
    count,offset=19968,0;norms=[]
    state(RUN,'running','compute_rank_four_frobenius_norms')
    for j,s in enumerate(snap):
        p=folder/s['file']; assert sha(p)==s['sha256'];n=s['end']-s['start']
        norm=torch.zeros(n,dtype=torch.float64)
        with open_t(p,framework='pt') as f:
            for l in range(252):
                a=f.get_tensor(f'L{l:03d}.left').float();b=f.get_tensor(f'L{l:03d}.right').float()
                aa=a.transpose(1,2)@a;bb=b.transpose(1,2)@b
                norm+=(aa*bb).sum(dim=(1,2),dtype=torch.float64)
        norms.extend(norm.clamp_min(0).sqrt().tolist())
        progress(RUN,j+1,len(snap),'compute_rank_four_frobenius_norms')
    assert len(norms)==count
    norm=np.array(norms);assert np.isfinite(norm).all() and norm.min()>0
    np.save(D/'projected_train_norm.npy',norm)
    rows=[json.loads(l) for l in (run_path('behavior-scale-retrieval')/'corpus-labels.jsonl').open()]
    br=[json.loads(l) for l in (run_path('behavior-scale-brace-retrieval')/'corpus-labels.jsonl').open()]
    assert [r['turn'] for r in rows]==[r['turn'] for r in br]
    bknown={'parser_rejected','accepted_warning','accepted_clean'}
    labels={'hard_rejection':[outcomes(r)['repeated_rejection_after_rejection'] for r in rows],
            'warning_vs_strict':[outcomes(r)['accepted_warning'] for r in rows],
            'python_heredoc':[outcomes(r)['python_heredoc'] for r in rows],
            'brace_capture':[bool(r.get('strict_brace_capture')) if r['observed_status'] in bknown else None for r in br]}
    output={}
    for stage in (h.name,'behavior-scale-brace-attribution'):
        with np.load(run_path(stage)/'scores.npz',allow_pickle=False) as pack:
            assert pack['turn_index'].tolist()==[r['turn'] for r in rows]
            for j,key in enumerate(pack['query_id'].tolist()):
                if not key.endswith('__mean'):continue
                fam=key.split('__')[1];y=labels[fam]
                x=pack['lorif'][j]
                entry={'spearman_abs_score_norm':corr(rank(abs(x)),rank(norm))}
                for variant,scores in [('raw',x),('divided_by_projected_norm',x/norm)]:
                    order=np.argsort(-scores,kind='stable')
                    def tail(indices):
                        seen=set();known=[]
                        for ix in indices:
                            sid=rows[ix]['published_row']
                            if sid in seen:continue
                            known.append(y[ix]);seen.add(sid)
                            if len(seen)==12:break
                        return {'positive':sum(v is True for v in known),'known':sum(v is not None for v in known)}
                    entry[variant]={'auc':auc(np,scores,y),'absolute_auc':auc(np,abs(scores),y),
                                    'top':tail(order),'bottom':tail(order[::-1])}
                output[key]=entry
    put(D/'norm-diagnostic.json',{'norm':'Euclidean projected Frobenius norm reconstructed from saved rank-4 factors. Division is diagnostic, not the LoRIF inverse-curvature norm.','queries':output})
    finish(RUN,{'metrics':{'indexed_turns':count,'queries':len(output),'norm_min':float(norm.min()),
                           'norm_median':float(np.median(norm)),'norm_max':float(norm.max())},'source':'norm-diagnostic.json'})
if __name__=='__main__':main()
