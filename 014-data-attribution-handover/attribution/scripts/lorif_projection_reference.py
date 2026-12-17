"""Unprojected calibration on three real transformer blocks; no network or model updates."""
import hashlib
import json
import os
from pathlib import Path
import random
import sys
from common import ROOT,CONFIG,get,put,now,sha,run_path,state,progress,finish
D=run_path('lorif-projection-reference')
BLOCKS=(0,17,35)
WIDTHS=(0.5,1,2,4)
SOURCES=[('behavior-scale-all-draws-attribution','full__hard_rejection__mean'),
         ('behavior-scale-format-attribution','action__python_heredoc__mean'),
         ('outcome-field-selection-attribution','action__natural__mean')]
SEEDS=(42,314)

def prep():
    if (D/'plan.json').exists():return get(D/'plan.json')
    rng=random.Random(120426)
    snapshot=get(run_path('behavior-scale-all-draws-attribution')/'index-snapshot.json')['shards']
    retained={i for s in snapshot for i in range(s['start'],s['end'])}
    groups={}
    with (run_path('prepare')/'turns.jsonl').open() as stream:
        for line in stream:
            t=json.loads(line);i=t['index']
            if i>max_id: break
            if i in retained and 24<=t['end']-t['start']<=1536 and t['end']-t['left']<=12288:
                groups.setdefault(t['row'],[]).append(t)
    rows=list(groups);rows.sort();rng.shuffle(rows)
    chosen=[rng.choice(groups[row]) for row in rows[:80]]
    assert len(chosen)==80
    qspec=[]
    for run,key in SOURCES:
        folder=run_path(run);q=get(folder/'scope-plan.json')['aggregates']
        c=next(r for r in q if r['id']==key)
        qspec.append({'source':run,'id':key,'weights':c['weights'],'scope':c['scope'],
                      'token_sha':sha(folder/'query-tokens.json'),'plan_sha':sha(folder/'query-plan.json')})
    data={'fixed_at':now(),'selection':'Random distinct source rows; one original complete turn per source; no ranks or target labels used',
          'calibration':chosen[:32],'test':chosen[32:],'queries':qspec,'blocks':BLOCKS,'seeds':SEEDS,'per_axis_relative_width':WIDTHS,
          'reference':'Exact FP32 unprojected weight gradient, Gram accumulated FP64; within specified 21 matrices, no example factorization.',
          'covariance':'32 held-apart source rows; lambda is 0.5 times the mean eigenvalue on their sample-space spectrum of RAW K/n, kept identical across widths within a layer'}
    put(D/'plan.json',data);return data

def work():
    import numpy as np
    import torch
    from safetensors import safe_open
    from torch.nn import functional as F
    from torch.utils.checkpoint import checkpoint
    from collect import Rows,model_and_attention
    from attribution_compat import require_cuda_profile
    from lorif.collector import rademacher_projection,stable_hash32
    meta=get(D/'plan.json')
    dev=require_cuda_profile('turn-h200')
    torch.set_num_threads(4);torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32=False
    model,attention=model_and_attention();assert attention=='flash_attention_2'
    historical=get(run_path('pilot')/'result.json')['projection']
    rows=Rows(); turns=meta['calibration']+meta['test'];nq=len(meta['queries']);N=nq+len(turns)
    items=[]
    for qix,spec in enumerate(meta['queries']):
        f=run_path(spec['source'])/'query-tokens.json';assert sha(f)==spec['token_sha']
        for j,q in enumerate(get(f)['queries']):
            w=spec['weights'].get(q['id'],0)
            if w:
                items.append((qix,w,q['ids'],q['scopes'][spec['scope']],False,q['id'],(spec,j)))
    for ix,t in enumerate(turns,nq):
        windows=list(rows.windows(t));assert len(windows)==1
        ids,start=windows[0];items.append((ix,1,ids,[[start,len(ids)]],True,str(t['index']),None))
    modules=dict(model.named_modules())
    for offset,block in enumerate(BLOCKS):
        out=D/f'gram-{block:02d}.npz'
        marker=out.with_suffix('.json')
        if out.exists() and marker.exists() and get(marker)['sha256']==sha(out):continue
        names=[n for n in modules if n.startswith(f'model.layers.{block}.') and n.rsplit('.',1)[-1] in CONFIG['projection_factors']]
        assert len(names)==7
        mats={n:torch.empty((N,modules[n].in_features,modules[n].out_features),dtype=torch.float32) for n in names}
        for x in mats.values():x[:nq].zero_()
        capture={};handles=[];agreement=[]
        def hook(n):
            def f(module,args,y):
                if not torch.is_grad_enabled() or not y.requires_grad:return
                x=args[0].detach()
                def b(dy):
                    with torch.no_grad():
                        g=x[0].float().T @ dy[0].float()
                        if n in capture:capture[n].add_(g)
                        else:capture[n]=g
                y.register_hook(b)
            return f
        for name in names:handles.append(modules[name].register_forward_hook(hook(name)))
        for i,(dest,w,ids,spans,is_train,identifier,detail) in enumerate(items):
            capture.clear();end=spans[-1][1]
            x=torch.tensor(ids[:end],device='cuda',dtype=torch.long)[None]
            hidden=model.model(input_ids=x,use_cache=False).last_hidden_state[0]
            def loss_chunk(h,y):return F.cross_entropy(model.lm_head(h).float(),y,reduction='sum')
            losses=[];count=sum(b-a for a,b in spans)
            for a,b in spans:
                for left in range(a,b,256):
                    right=min(left+256,b);h=hidden[left-1:right-1];y=x[0,left:right]
                    losses.append(checkpoint(loss_chunk,h,y,use_reentrant=True) if count>256 else loss_chunk(h,y))
            loss=torch.stack(losses).sum()/count
            loss.backward()
            assert set(capture)==set(names) and torch.isfinite(loss)
            for n in names:
                z=capture[n].cpu()
                if is_train:mats[n][dest].copy_(z)
                else:mats[n][dest].add_(z,alpha=w)
            if not is_train and (i==0 or meta['queries'][dest]['id']!=meta['queries'][items[max(0,i-1)][0]]['id']):
                spec,j=detail;sf=run_path(spec['source'])/'elementary'/f'q{j:04d}.safetensors'
                mk=get(sf.with_suffix('.json'))
                offset_vector=0
                with safe_open(sf,framework='pt') as reader:
                    vec=reader.get_tensor(mk['aliases'].get(spec['scope'],spec['scope'])).to('cuda').float()
                    for layer in historical['layers']:
                        n=layer['name'];a=layer['projected_input_dim'];b=layer['projected_output_dim']
                        if n in names:
                            pp,qq=axes(n,modules[n],42,1,historical,rademacher_projection,stable_hash32,torch)
                            fit=pp.T@capture[n]@qq;ref=vec[offset_vector:offset_vector+a*b].reshape(a,b)
                            agreement.append({'query':identifier,'layer':n,'cosine':float(F.cosine_similarity(fit.flatten(),ref.flatten(),dim=0)),'relative_error':float((fit-ref).norm()/ref.norm().clamp_min(1e-12))})
                        offset_vector+=a*b
            del hidden,loss,losses,x,h,y;capture.clear()
            if (i+1)%8==0 or i+1==len(items):progress(D.name,i+1,len(items),f'block_{block}_unprojected_backward',block=block)
        for h in handles:h.remove()
        del handles;torch.cuda.empty_cache()
        arrays={}
        for ln,n in enumerate(names):
            m=mats.pop(n);flat=m.flatten(1);K=torch.zeros((N,N),device='cuda',dtype=torch.float64)
            for chunk in flat.split(131072,dim=1):
                tmp=chunk.contiguous().to('cuda',dtype=torch.float64);K.add_(tmp@tmp.T)
            arrays[f'{n}/exact']=K.cpu().numpy()
            for seed in SEEDS:
                p,q=axes(n,modules[n],seed,4,historical,rademacher_projection,stable_hash32,torch)
                buff=[]
                for raw in m.split(2):
                    buff.append((p.T@raw.to('cuda')@q).contiguous())
                wide=torch.cat(buff);del buff
                for width in WIDTHS:
                    da=int(p.shape[1]*width/4);db=int(q.shape[1]*width/4)
                    small=wide[:,:da,:db].reshape(N,-1).double()*(4/width)
                    arrays[f'{n}/s{seed}-w{width:g}']=(small@small.T).cpu().numpy()
                del wide,small
            del m,flat;torch.cuda.empty_cache()
            progress(D.name,ln+1,len(names),f'block_{block}_reference_gram',block=block)
        tmp=out.with_suffix('.partial.npz');np.savez_compressed(tmp,**arrays);os.replace(tmp,out)
        put(marker,{'block':block,'sha256':sha(out),'n':N,'query_gradient_checks':agreement,'profile':dev,'plan_sha256':sha(D/'plan.json')})
    analyze()

def axes(n,layer,seed,width,historical,proj,h32,torch):
    vals=[];factor=CONFIG['projection_factors'][n.rsplit('.',1)[-1]]
    for label,dimension in [('input',layer.in_features),('output',layer.out_features)]:
        base=dimension//factor
        blocks=[]
        for j in range(width):
            salt=f'{n}:{label}' if j==0 else f'{n}:{label}:extra{j}'
            matrix=proj(dimension,base,seed=seed ^ h32(salt),normalization='jl')
            if seed==42 and j==0:
                expected=historical['projection_sha256_by_module'][n][0 if label=='input' else 1]
                assert hashlib.sha256(matrix.numpy().tobytes()).hexdigest()==expected
            blocks.append(matrix)
        vals.append((torch.cat(blocks,dim=1)/(width**0.5)).to('cuda'))
    return vals

def analyze():
    import numpy as np
    from scipy.stats import spearmanr
    plan=get(D/'plan.json');qn=len(plan['queries']);m=len(plan['calibration'])
    qi=np.arange(qn);ci=np.arange(qn,qn+m);ti=np.arange(qn+m,qn+m+len(plan['test']))
    aggregate={};bydepth={};diag={}
    for depth in BLOCKS:
        v=np.load(D/f'gram-{depth:02d}.npz',allow_pickle=False)
        for name in sorted({n.split('/')[0] for n in v.files}):
            exact=v[name+'/exact'];lam=.5*np.trace(exact[np.ix_(ci,ci)])/(m*m)
            assert lam>0
            diag[name]={'lambda':float(lam),'raw_calibration_trace':float(np.trace(exact[np.ix_(ci,ci)]))}
            for key in (s for s in v.files if s.split('/')[0]==name):
                config=key.split('/')[1];K=v[key]
                dot=K[np.ix_(qi,ti)]
                reg=(dot-K[np.ix_(qi,ci)]@np.linalg.solve(K[np.ix_(ci,ci)]+np.eye(m)*(m*lam),K[np.ix_(ci,ti)]))/lam
                for metric,vec in [('dot',dot),('ridge',reg)]:
                    aggregate.setdefault((metric,config),np.zeros_like(vec))[:]+=vec
                    bydepth.setdefault((depth,metric,config),np.zeros_like(vec))[:]+=vec
    def metric(ref,v):
        n=len(v);n10=min(10,n)
        return {'spearman':float(spearmanr(ref,v).statistic),'pearson':float(np.corrcoef(ref,v)[0,1]),
                'rel_l2':float(np.linalg.norm(v-ref)/np.linalg.norm(ref)),
                'top10_overlap':len(set(np.argsort(-ref)[:n10])&set(np.argsort(-v)[:n10]))/n10,
                'bottom10_overlap':len(set(np.argsort(ref)[:n10])&set(np.argsort(v)[:n10]))/n10}
    result={}
    for (mode,cfg),v in aggregate.items():
        if cfg=='exact':continue
        result.setdefault(mode,{})[cfg]=[dict(query=q['id'],**metric(aggregate[mode,'exact'][i],v[i])) for i,q in enumerate(plan['queries'])]
    depth_result={}
    for (depth,mode,cfg),v in bydepth.items():
        if cfg=='exact':continue
        depth_result.setdefault(str(depth),{}).setdefault(mode,{})[cfg]=[metric(bydepth[depth,mode,'exact'][i],v[i]) for i in range(qn)]
    put(D/'comparison.json',{'per_query':result,'per_depth':depth_result,'damping':diag})
    np.savez_compressed(D/'paired-scores.npz',**{k+'__'+j:v for (k,j),v in aggregate.items()})
    summary={mode:{k:{m:float(np.median([r[m] for r in vals])) for m in ['spearman','top10_overlap','bottom10_overlap','rel_l2']} for k,vals in cs.items()} for mode,cs in result.items()}
    put(D/'summary.json',summary)
    progress(D.name,3,3,'all_reference_blocks_scored')
    finish(D.name,{'metrics':{'exact_modules':21,'curvature_turns':m,'ranking_turns':len(ti),'behavior_queries':qn,
       'production_dot_median_spearman':summary['dot']['s42-w1']['spearman'],'production_ridge_median_spearman':summary['ridge']['s42-w1']['spearman'],
       'production_ridge_median_top10':summary['ridge']['s42-w1']['top10_overlap']},'tables':'comparison.json','summary':'summary.json'})
    print(json.dumps(summary,indent=2),flush=True)

if __name__=='__main__':
    max_id=max(r['end'] for r in get(run_path('behavior-scale-all-draws-attribution')/'index-snapshot.json')['shards'])-1
    if sys.argv[1]=='prepare':prep()
    elif sys.argv[1]=='analyze':analyze()
    else:work()

