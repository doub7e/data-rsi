"""Partition the original 71-response query into first two current targets and the complete remainder."""
import hashlib,json,os,sys,time
from common import CONFIG,ROOT,get,put,run_path,now,sha,state,progress,finish
RUN='top-readback-all-first2';D=run_path(RUN)
A=run_path('behavior-scale-all-draws-attribution')
KEY='full__hard_rejection__mean'
JOB='lorif-all-first2-h200-1204'

def register():
    if not (D/'run.json').exists():
        put(D/'run.json',{'schema_version':1,'id':RUN,'title':'LoRIF · 原 71 个回复的最初两 token 对全库排名的贡献',
            'created_at':now(),'kind':'analysis','status':'planned','parameters':{'source_query':KEY,'training_pool':19968,
            'source_replies':71,'scope':'sum first 2 token losses / original whole reply label count','remainder':'original full gradient minus first-two contribution',
            'models':['published 128 tail-corrected','FP64 complete Gram using same archived damping']},
            'sources':{k:f'runs/{RUN}/{v}.json' for k,v in [('status','state'),('progress','progress'),('results','result')]},
            'artifacts':[{'label':'所有原始排序的前后12','path':f'runs/{RUN}/rank-lists.json'},
              {'label':'原始前三、精确前五、分数贡献','path':f'runs/{RUN}/anchor-scores.json'},
              {'label':'全部 71 个采样及其原分母','path':f'runs/{RUN}/weights.json'},
              {'label':'数值与解读','path':f'runs/{RUN}/REPORT.md'}]})
        state(RUN,'planned','fixed_full_query_and_all_training_turns')
    from supervise import jobs,call
    c=get(run_path('behavior-scale-equivalent-attribution')/'attempts/lorif-equivalent-h200-1203.json')['command'];c[c.index('--name')+1]=JOB
    c[-1]=str(ROOT/'scripts/run_all_first2.sh').replace('/mnt/cvlab/scratch','/scratch',1)
    m=get(D/'run.json');m['job']={'provider':'runai','namespace':'runai-cvlab-shuli','name':JOB};put(D/'run.json',m)
    if JOB not in jobs() and not (D/'complete.json').exists():
        put(D/'attempts'/f'{JOB}.json',{'at':now(),'command':c});print(call(c,90));state(RUN,'queued','submitted',job=JOB)

def build():
    import torch
    import torch.nn.functional as F
    from safetensors.torch import load_file,save_file
    from collect import Collector,model_and_attention
    from attribution_compat import require_attribution_compatibility,require_cuda_profile
    identity=require_cuda_profile('turn-h200')
    torch.manual_seed(CONFIG['projection_seed']);torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False
    setup=get(A/'scope-plan.json');qmap=next(c['weights'] for c in setup['aggregates'] if c['id']==KEY)
    toks=get(A/'query-tokens.json');assert sha(A/'query-tokens.json')==setup['token_file_sha256'] and toks['query_plan_sha256']==sha(A/'query-plan.json')
    assert len(qmap)==71
    source=get(A/'query-plan.json');queries={r['id']:(j,r) for j,r in enumerate(source['queries'])}
    rows=[];causes={}
    for row in toks['queries']:
        rid=row['id']
        if rid not in qmap:continue
        a,b=row['target_start'],row['target_end']
        assert row['scopes']['full']==[[a,b]] and b-a>=2
        raw=(a,tuple(row['ids'][:a+2]));hashed=hashlib.sha256(json.dumps(raw,separators=(',',':')).encode()).hexdigest()
        causes.setdefault(hashed,[]).append(row)
        rows.append({'id':rid,'cause':hashed,'first_two':row['ids'][a:a+2],'N':b-a,'w':qmap[rid],'context':queries[rid][1]['context_id']})
    assert len(rows)==71
    model,attn=model_and_attention();assert attn=='flash_attention_2';col=Collector(model)
    identity.update(model_revision=CONFIG['model_revision'],projection_sha256_by_module=col.projection_hashes)
    require_attribution_compatibility(get(run_path('index')/'attribution-identity.json')['identity'],identity)
    layers=get(run_path('pilot')/'result.json')['projection']['layers']
    def gradient(row,truncated):
        a,b=row['target_start'],row['target_end']
        ids=torch.tensor(row['ids'][:a+2 if truncated else b],device='cuda')[None]
        col.gradients.clear();hidden=model.model(input_ids=ids,use_cache=False).last_hidden_state[0]
        loss=F.cross_entropy(model.lm_head(hidden[a-1:a+1]).float(),ids[0,a:a+2],reduction='sum')/(b-a)
        loss.backward()
        v=torch.cat([col.gradients[l['name']].flatten() for l in layers]).detach().cpu()
        assert torch.isfinite(v).all()
        return v
    versus=[];weighted={}
    state(RUN,'running','h200_first_two_distinct_causal_prefixes')
    gdir=D/'unit-first2';gdir.mkdir(exist_ok=True)
    for k,(key,group) in enumerate(causes.items()):
        special=next((r for r in group if r['id']=='fix_async_worker_queue--s02--c005-s06'),None)
        base=special or group[0];N=base['target_end']-base['target_start']
        fpath=gdir/(key+'.safetensors');meta=fpath.with_suffix('.json')
        if fpath.is_file() and meta.is_file():
            rec=get(meta);assert rec['sha256']==sha(fpath) and rec['N']==N
            v=load_file(fpath)['first2']
        else:
            v=gradient(base,True)
            if special is not None:
                prior=run_path('top-readback-query-whitespace');bt=next(x for x in get(prior/'query-tokens.json')['queries'] if x['id']=='000')
                assert bt['ids']==base['ids'] and bt['target_start']==base['target_start']
                other=load_file(prior/'elementary/000.safetensors')['first2'];mode='independent_original_full_forward'
            else:
                other=gradient(base,False);mode='new_same_target_full_forward'
            rec={'representative':base['id'],'N':N,'method_of_check':mode,
                 'rel_l2_truncated_vs_full':float((v-other).norm()/other.norm().clamp_min(1e-20)),
                 'cos_truncated_vs_full':float(F.cosine_similarity(v[None],other[None]))}
            # Use the true full-forward representative, preserving the sequence's actual softmax context.
            # Math allows replicating it for identical causal prefix and renormalizing to each whole length.
            v=other
            temp=fpath.with_suffix('.partial');save_file({'first2':v.contiguous()},str(temp));os.replace(temp,fpath)
            put(meta,{**rec,'sha256':sha(fpath)})
        versus.append(rec)
        combined=sum(qmap[r['id']]*N/(r['target_end']-r['target_start']) for r in group)
        weighted[key]=combined*v.float()
        progress(RUN,k+1,len(causes),'unique_first_two_query_gradients')
    for h in col.handles:h.remove()
    del model,col;torch.cuda.empty_cache()
    # Whole query follows original aggregating order. Compare it against the historical total separately.
    qs=[];ws=[]
    for row in rows:
        j,spec=queries[row['id']];p=A/'elementary'/f'q{j:04d}.safetensors';m=get(p.with_suffix('.json'))
        assert m['id']==row['id'] and sha(p)==m['sha256']
        qs.append(load_file(p)[m['aliases'].get('full','full')]);ws.append(row['w'])
    full=(torch.tensor(ws,device='cuda',dtype=torch.float32)@torch.stack(qs).cuda()).cpu()
    first=sum(weighted.values())
    Q=torch.stack([full,first,full-first])
    outfile=D/'query-parts.safetensors';save_file({'parts':Q.contiguous()},str(outfile))
    put(D/'weights.json',{'rows':rows,'checkpoint_sha256':sha(outfile),'checks':versus,'n_unique_causal_prefixes':len(causes),
          'notes':'Every contribution uses its original N and task/prompt/class weight. Full-forward representative used per exact identical prefix+first2, with the mean loss rescaled for each N.'})


def score():
    import numpy as np,torch
    from safetensors.torch import load_file
    from lorif.curvature import fit_curvature
    from lorif.factors import Factors
    from lorif_rank_calibration import common_metrics
    from attribution_compat import require_cuda_profile
    import tbv2_attribution as old
    require_cuda_profile('turn-h200')
    torch.manual_seed(CONFIG['projection_seed']);torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False
    layers=get(run_path('pilot')/'result.json')['projection']['layers']
    parts=load_file(D/'query-parts.safetensors')['parts'].cuda()
    opts=get(A/'curvature-summary.json');o=opts['options'];arch={r['layer']:r for r in opts['stats']}
    old.RUN,old.DEST=RUN,D;sh,ids=old.index_snapshot();assert len(ids)==19968
    Fs=old.stage_factors(sh,layers,len(ids),get(run_path('pilot')/'result.json')['projection']['turns_ledger_sha256'])
    scores={k:np.zeros((3,len(ids)),np.float64) for k in ('rank128','exact')};off=0
    state(RUN,'running','two_curvatures_complete_original_index')
    for i,l in enumerate(layers):
        n=l['name'];f=Fs.pop(n);d=l['projected_input_dim']*l['projected_output_dim']
        q=parts[:,off:off+d].contiguous();off+=d
        G=f.to(dtype=torch.float32).dense().flatten(1)
        gd=G.double();cm=gd.T@gd;cm.diagonal().add_(arch[n]['damping'])
        L=torch.linalg.cholesky(cm);w=torch.cholesky_solve(q.double().T.contiguous(),L).T.contiguous()
        scores['exact']+=(w@gd.T).cpu().numpy()
        del gd,cm,L,w
        def batches():
            for j in range(0,len(ids),4096):yield Factors(f.left[j:j+4096],f.right[j:j+4096])
        cur=fit_curvature(batches,f.shape,num_examples=len(ids),rank=128,oversample=o['oversample'],num_power_iterations=o['num_power_iterations'],
             damping_multiplier=o['damping_multiplier'],mode=o['mode'],seed=o['seed'],device='cuda:0',dtype=torch.float32)
        qv=q@cur.right_vectors;invq=(q-qv@cur.right_vectors.T)/(cur.damping+cur.tail_variance)+(qv/(cur.damping+cur.singular_values.square()))@cur.right_vectors.T
        scores['rank128']+=(invq@G.T).double().cpu().numpy()
        if (i+1)%8==0 or i+1==len(layers):progress(RUN,i+1,len(layers),'scored_all_19968')
    np.savez_compressed(D/'scores.npz',**scores,turn_ids=ids,query_ids=['full','first2','rest'])
    histories=np.load(run_path('lorif-rank-calibration')/'full-rankings.npz')
    assert histories['turn_ids'].tolist()==ids and histories['query_ids'].tolist()[0]=='parser'
    chosen=[5776,1443,1681,8683,14645,8981]
    refs={};heads={};anch={};metrics={}
    for mo,bank in scores.items():
        orig=histories['128' if mo=='rank128' else 'dense'][0]
        refs[mo]={'max_abs_vs_original':float(abs(bank[0]-orig).max()),'additivity_max_abs':float(abs(bank[0]-bank[1]-bank[2]).max()),
          'additivity_relative':float(np.linalg.norm(bank[0]-bank[1]-bank[2])/np.linalg.norm(bank[0]))}
        assert refs[mo]['max_abs_vs_original']<2e-5 and refs[mo]['additivity_max_abs']<2e-5,refs[mo]
        heads[mo]={};anch[mo]={str(t):{} for t in chosen}
        for ix,key in enumerate(('full','first2','rest')):
            ordered=np.argsort(-bank[ix],kind='stable');inverse=np.argsort(ordered)+1
            def record(i):return {'turn':ids[i],'score':float(bank[ix,i]),'positive_rank':int(inverse[i])}
            heads[mo][key]={'top':[record(j) for j in ordered[:12]],'bottom':[record(j) for j in ordered[::-1][:12]]}
            for t in chosen:anch[mo][str(t)][key]=record(ids.index(t))
        metrics[mo]={k:common_metrics(bank[i],bank[0]) for i,k in [(1,'first2_vs_full'),(2,'rest_vs_full')]}
        metrics[mo]['first2_l2_fraction']=float(np.linalg.norm(bank[1])/np.linalg.norm(bank[0]))
        metrics[mo]['remaining_l2_fraction']=float(np.linalg.norm(bank[2])/np.linalg.norm(bank[0]))
    put(D/'anchor-scores.json',anch);put(D/'rank-lists.json',heads);put(D/'component-checks.json',{'calibration':refs,'comparisons':metrics})
    doc=['# 原始 71 个回复的首两个目标 token 是否决定整体排序','',
      '固定 71 个 query 及其原权重。每个回复取最初两个监督 token 的损失之和并除以该完整回复原先的 token 数。同一因果前缀且首两个 token 完全相同的回复共享首段梯度，并按各自完整长度换算。余下向量为原始存档完整梯度减首段梯度。两部分分别用同一训练库和同一阻尼独立打分。','',
      '|曲率|训练 turn|完整分数/全库排名|首两 token 分数/排名|正文其余分数/排名|','|---|---:|---:|---:|---:|']
    for model in scores:
        for t,a in anch[model].items():
            doc.append('| '+model+' | '+t+' | '+' | '.join(f"{a[k]['score']:+.4f} / {a[k]['positive_rank']}" for k in ('full','first2','rest'))+' |')
    doc+=['','|曲率|去掉前两 token 后与完整排序 Spearman|去掉前两 token 后正/负前10重合|首段分数向量范数 / 完整范数|复原完整原排名最大分差|分数逐项加和最大残差|','|---|---:|---|---:|---:|---:|']
    for mo in scores:
        m=metrics[mo];c=m['rest_vs_full'];r=refs[mo]
        doc.append(f"| {mo} | {c['spearman']:.3f} | {c['top10_common']}/{c['bottom10_common']} | {m['first2_l2_fraction']:.3f} | {r['max_abs_vs_original']:.3g} | {r['additivity_max_abs']:.3g} |")
    ww=get(D/'weights.json');checks=ww['checks']
    doc+=['',f"71 条回复实际形成 {ww['n_unique_causal_prefixes']} 个不同的因果前缀与首 token 组合。短前向和代表回复完整前向所得的首段梯度相对差范围为 {min(r['rel_l2_truncated_vs_full'] for r in checks):.3g} 到 {max(r['rel_l2_truncated_vs_full'] for r in checks):.3g}，最后使用代表回复完整前向所得梯度。训练参数没有更新。",'',
         '[三个方向未筛选正负前 12](rank-lists.json) · [每条回复权重与真实 token](weights.json) · [完整数值检查](component-checks.json)']
    (D/'REPORT.md').write_text('\n'.join(doc)+'\n')
    finish(RUN,{'metrics':{'all_replies':71,'unfiltered_turns':19968,'unique_first_two_prefixes':ww['n_unique_causal_prefixes'],
        'rank128_without_first2_spearman':metrics['rank128']['rest_vs_full']['spearman'],
        'exact_without_first2_spearman':metrics['exact']['rest_vs_full']['spearman'],
        'max_score_additivity_residual':max(q['additivity_max_abs'] for q in refs.values())},'report':'REPORT.md'})

if __name__=='__main__':
    if sys.argv[1]=='register':register()
    else:
        if not (D/'weights.json').exists():build()
        score()

