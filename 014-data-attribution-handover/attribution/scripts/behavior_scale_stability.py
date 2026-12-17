"""Sample-size curves using disjoint sets of tasks, equal weight per task."""
import os,random
import numpy as np
from common import ROOT,get,put,run_path
R=run_path(get(ROOT/os.environ.get('TBV2_AUDIT_CONFIG','configs/behavior-scale.json'))['run_prefix']+'-attribution')


def cosine(gram,a,b):
    ab=float(a@gram@b)
    denom=np.sqrt(max(0,float(a@gram@a))*max(0,float(b@gram@b)))
    return ab/denom if denom>0 else None


def main():
    plan=get(R/'query-plan.json')
    data=np.load(R/'elementary-gram.npz',allow_pickle=False)
    names=data['query_ids'].tolist()
    index={n:i for i,n in enumerate(names)}
    weights={x['id']:x['weights'] for x in plan['contrasts']}
    def vector(w):
        v=np.zeros(len(names))
        for name,f in w.items():v[index[name]]=f
        return v
    output={}
    for family,details in plan['families'].items():
        tasks=sorted(set(p['task'] for p in details['pairs']))
        if not tasks:continue
        vectors=[]
        for task in tasks:
            context={}
            for p in details['pairs']:
                if p['task']!=task:continue
                v=np.zeros(len(names));v[index[p['positive']]]=1;v[index[p['negative']]]=-1
                context.setdefault(p['context_id'],[]).append(v)
            vectors.append(np.mean([np.mean(rows,axis=0) for rows in context.values()],axis=0))
        v=np.stack(vectors)
        for scope in data.files:
            if scope=='query_ids':continue
            G=data[scope];small=v@G@v.T
            item={'tasks':tasks,'task_count':len(tasks),'n_contexts':details['context_count'],'task_subset_cosine':{}}
            sizes=sorted({x for x in [1,2,4,8,len(tasks)//2] if x>0 and x*2<=len(tasks)})
            for size in sizes:
                rng=random.Random(9233+size)
                values=[]
                for _ in range(300):
                    draw=rng.sample(range(len(tasks)),size*2)
                    a=np.zeros(len(tasks));a[draw[:size]]=1/size
                    b=np.zeros(len(tasks));b[draw[size:]]=1/size
                    c=cosine(small,a,b)
                    if c is not None:values.append(c)
                if values:
                    item['task_subset_cosine'][str(size)]={'median':float(np.median(values)),
                        'p10':float(np.quantile(values,.1)),'p90':float(np.quantile(values,.9)),
                        'positive_fraction':float(np.mean(np.array(values)>0))}
            for label,a,b in [('seed','seed_even','seed_odd'),('task','task_half_a','task_half_b')]:
                ka,kb=family+'__'+a,family+'__'+b
                if ka in weights and kb in weights:
                    item[label+'_half_cosine']=cosine(G,vector(weights[ka]),vector(weights[kb]))
            output[family+'/'+scope]=item
    put(R/'stability.json',{'results':output,'definition':'Projected gradient cosine, before curvature. Disjoint-task subsamples, 300 random draws, empirical ranges not confidence intervals.'})

if __name__=='__main__':main()
