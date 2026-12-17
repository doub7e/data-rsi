"""Render the audit score and train-side retrieval results without interpolation or smoothing."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from common import run_path,get
from pathlib import Path

r=run_path('outcome-audit-round2')
fig,axes=plt.subplots(1,2,figsize=(10.7,4.4),layout='constrained')
a,b=axes
pairs=get(run_path('outcome-quote-outcome')/'paired-sandbox-results.json')
for i,k in enumerate(sorted(x.split('/')[0] for x in pairs if x.endswith('/quoted'))):
    def find_score(row):
        for key in ('score','reward','official_score','verifier_score'):
            if isinstance(row.get(key),(float,int)):return row[key]
        for v in row.values():
            if isinstance(v,dict):
                z=find_score(v)
                if z is not None:return z
        return None
    before=find_score(pairs[k+'/quoted']);after=find_score(pairs[k+'/bare'])
    if before is None or after is None:continue
    a.plot([0,1],[before,after],marker='o',label=k,lw=1.8)
a.set(xticks=[0,1],xticklabels=['Natural, quoted','Remove quotes'],ylabel='Original task score (0–1)',ylim=(-.04,1.04),title='Official bash-log-processor-fix verifier')
a.legend(fontsize=8)
values=[]
for label,prefix,q in [('Field selection','outcome-field-selection','action__natural__mean'),('Quote vs bare','outcome-quote','action__observed__mean'),('Variables, quote fixed','outcome-quote-support','action__sensitivity__mean')]:
    vals=[]
    for stage,pool in [('-attribution','all'),('-b300','outside_h200')]:
        f=run_path(prefix+'-retrieval')/(prefix+stage+'.json')
        if not f.exists():vals.append(None);continue
        data=get(f)
        if prefix=='outcome-field-selection':
            vals.append(data[pool][q]['exclusive_operation']['auc'])
        else:vals.append(data['results'][pool][q]['same_quoted_style_sensitive_vs_neutral']['auc'])
    values.append((label,vals))
for j,col in enumerate(('#287a74','#90664c')):
    for i,(_,vs) in enumerate(values):
        if vs[j] is not None:b.scatter(i+(.065 if j else -.065),vs[j],c=col,s=45,label=['H200 turns','B300 other source rows'][j] if (i==0 or (i==1 and j==0)) else None)
b.axhline(.5,lw=.8,c='gray',ls='--')
b.set(xticks=list(range(len(values))),xticklabels=[x[0].replace(', ','\n').replace(' vs ',' vs\n') for x in values],ylim=(0,1.03),ylabel='AUROC within eligible opportunities',title='Retrieval within comparable training examples')
handles,labels=b.get_legend_handles_labels();u=dict(zip(labels,handles));b.legend(u.values(),u.keys(),fontsize=8)
for ax in axes:ax.spines[['top','right']].set_visible(False)
fig.savefig(r/'outcome-and-retrieval.png',dpi=170)

