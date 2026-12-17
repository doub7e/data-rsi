"""Predeclared module-width combinations on the same saved raw and projected real gradients."""
import numpy as np
from pathlib import Path
from scipy.stats import rankdata
from common import run_path,get,put,sha
D=run_path('lorif-projection-all-blocks')
# (attention multiplier, MLP multiplier). All combinations declared before full-depth scoring.
PROFILES={'current':(1,1),'same_dim_window_larger_attention':(2,1),'similar_budget_attention_weighted':(2,.5),
          'double_mlp_only':(1,2),'uniform_2x':(2,2),'larger_attention_4_2':(4,2),'larger_mlp_2_4':(2,4),'uniform_4x':(4,4)}
def compare(a,b):
    rows=[]
    for v,x in zip(a,b):
        ordered=lambda z,rev:np.argsort(-z if rev else z,kind='stable')[:10]
        rows.append({'spearman':float(np.corrcoef(rankdata(v),rankdata(x))[0,1]),'rel_l2':float(np.linalg.norm(v-x)/np.linalg.norm(x)),
                     'top10':len(set(ordered(v,True))&set(ordered(x,True))),'bottom10':len(set(ordered(v,False))&set(ordered(x,False)))})
    return rows
def main():
    plan=get(D/'plan.json');qs=len(plan['queries']);m=len(plan['calibration']);test=len(plan['test']);q=np.arange(qs);c=np.arange(qs,qs+m);t=np.arange(qs+m,qs+m+test)
    par={s['layer']:s['damping']/19968 for s in get(run_path('behavior-scale-all-draws-attribution')/'curvature-summary.json')['stats']}
    accum={};groups={};stats={}
    for b in plan['blocks']:
        f=D/f'gram-{b:02d}.npz';assert sha(f)==get(f.with_suffix('.json'))['sha256']
        with np.load(f,allow_pickle=False) as z:
            for n in sorted({k.split('/')[0] for k in z.files}):
                k0=z[n+'/exact'];label=n.split('.')[-1];is_attn='.self_attn.' in n
                lams={'finite_panel_lambda':.5*float(np.trace(k0[np.ix_(c,c)]))/(m*m),'production_lambda_equivalent_mean':par[n]}
                def vals(mat,lam):
                    raw=mat[np.ix_(q,t)]
                    return {'dot':raw,'ridge':(raw-mat[np.ix_(q,c)]@np.linalg.solve(mat[np.ix_(c,c)]+np.eye(m)*m*lam,mat[np.ix_(c,t)]))/lam}
                for damp,lam in lams.items():
                    raw=vals(k0,lam)
                    for metric,x in raw.items():accum[damp,'exact',metric]=accum.get((damp,'exact',metric),0.)+x
                    for seed in [42,314]:
                        observed={}
                        for prof,(att,mlp) in PROFILES.items():
                            w=att if is_attn else mlp
                            if w not in observed:observed[w]=vals(z[f'{n}/s{seed}-w{w:g}'],lam)
                            for metric,x in observed[w].items():accum[damp,prof+'@'+str(seed),metric]=accum.get((damp,prof+'@'+str(seed),metric),0.)+x
                        difference=observed[1]['ridge']-raw['ridge']
                        groups[damp,seed,label]=groups.get((damp,seed,label),0.)+difference
    for damp in ['finite_panel_lambda','production_lambda_equivalent_mean']:
        ref={k:accum[damp,'exact',k] for k in ['dot','ridge']};out={}
        for prof in PROFILES:
            for seed in [42,314]:
                k=prof+'@'+str(seed);out[k]={m:compare(accum[damp,k,m],ref[m]) for m in ref}
            # Two independent coordinates are scored separately; ensemble averages only the final scores.
            out[prof+'@ensemble']={m:compare((accum[damp,prof+'@42',m]+accum[damp,prof+'@314',m])/2,ref[m]) for m in ref}
        errors={}
        for seed in [42,314]:
            total=accum[damp,'current@'+str(seed),'ridge']-ref['ridge']
            errors[str(seed)]={k[2]:[float(np.dot(x,y)/max(np.dot(y,y),1e-30)) for x,y in zip(v,total)]
                            for k,v in groups.items() if k[:2]==(damp,seed)}
        stats[damp]={'per_query':out,'module_error_shares_for_current':errors}
    put(D/'mixed-widths.json',{'profiles':PROFILES,'query_order':[q['id'] for q in plan['queries']],'statistics':stats,
        'notes':'Module error shares use the signed projection onto the aggregate score error vector; can cancel. Production lambda divided by 19968 matches the mean covariance convention.'})
if __name__=='__main__':main()

