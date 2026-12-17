"""Check that projection conclusions survive absolute production damping and source resampling."""
import sys
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import rankdata,spearmanr
from common import get,put,run_path,sha

def evaluate(stage):
    d=run_path(stage);plan=get(d/'plan.json');qn=len(plan['queries']);m=len(plan['calibration'])
    qi=np.arange(qn);ca=np.arange(qn,qn+m);te=np.arange(qn+m,qn+m+len(plan['test']))
    lams={s['layer']:s['damping'] for s in get(run_path('behavior-scale-all-draws-attribution')/'curvature-summary.json')['stats']}
    acc={};rat=[];allmods=0
    for b in plan['blocks']:
        file=d/f'gram-{b:02d}.npz';assert sha(file)==get(file.with_suffix('.json'))['sha256']
        with np.load(file,allow_pickle=False) as z:
            for n in sorted({k.split('/')[0] for k in z.files}):
                K0=z[n+'/exact'];ls=lams[n]/19968;lt=.5*np.trace(K0[np.ix_(ca,ca)])/(m*m)
                rat.append(ls/lt);allmods+=1
                for k in z.files:
                    if not k.startswith(n+'/'):continue
                    name=k.split('/')[1];K=z[k]
                    for scale,lam in [('production_lambda',ls),('finite_panel_lambda',lt)]:
                        val=(K[np.ix_(qi,te)] - K[np.ix_(qi,ca)] @ np.linalg.solve(K[np.ix_(ca,ca)]+(m*lam)*np.eye(m),K[np.ix_(ca,te)]))/lam
                        acc[(scale,name)]=acc.get((scale,name),0.)+val
    stats={}
    for (scale,method),v in acc.items():
        if method=='exact':continue
        ref=acc[scale,'exact'];rr=[]
        for i,q in enumerate(plan['queries']):
            test=te.size;vec=v[i];exact=ref[i];rs=np.random.default_rng(91305+i).integers(test,size=(600,test))
            a=rankdata(exact[rs],axis=1);c=rankdata(vec[rs],axis=1);a-=a.mean(axis=1,keepdims=True);c-=c.mean(axis=1,keepdims=True)
            boots=(a*c).sum(1)/np.sqrt((a*a).sum(1)*(c*c).sum(1))
            rr.append({'query':q['id'],'spearman':float(spearmanr(exact,vec).statistic),'source_bootstrap_ci':np.quantile(boots,[.025,.975]).tolist(),
                       'relative_l2':float(np.linalg.norm(exact-vec)/np.linalg.norm(exact)),
                       'top10_overlap':len(set(np.argsort(-vec)[:10])&set(np.argsort(-exact)[:10]))/10,
                       'bottom10_overlap':len(set(np.argsort(vec)[:10])&set(np.argsort(exact)[:10]))/10})
        stats.setdefault(scale,{})[method]=rr
    medians={z:{k:{s:float(np.median([b[s] for b in v])) for s in ['spearman','relative_l2','top10_overlap','bottom10_overlap']} for k,v in a.items()} for z,a in stats.items()}
    put(d/'lambda-check.json',{'modules':allmods,'ranked_distinct_sources':len(te),'calibration_sources':m,'production_over_panel_lambda_range':[float(min(rat)),float(np.median(rat)),float(max(rat))],
        'lambda_convention':'Production G.T@G is a sum over 19968 original samples. Divide its saved lambda by 19968 to align with the panel mean covariance.', 'bootstrap':'600 paired source resamples of the ranking set only; calibration pool kept fixed','per_query':stats,'medians':medians})
    print(allmods,medians,flush=True)
if __name__=='__main__':evaluate(sys.argv[1])

