"""Isolate first-command launch tokens using the same frozen action denominator."""

import sys

from common import CONFIG, ROOT, finish, get, now, progress, put, sha, state
from same_prefix_pip_wrapper_map import D, OLD, RUN, register

SCOPES=('wrapper','payload','action_total')


def submit():
    from common import run_path
    from supervise import call, jobs

    assert (D/'split-plan.json').is_file()
    job=get(D/'run.json')['job']['name']
    if job in jobs() or (D/'complete.json').exists():
        return
    old=run_path('top-readback-rest-training')/'attempts/lorif-rest-train-h200-1204.json'
    command=get(old)['command']
    command[command.index('--name')+1]=job
    command[-1]=str(ROOT/'scripts/run_pip_wrapper_h200.sh').replace('/mnt/cvlab/scratch','/scratch',1)
    put(D/'attempts'/f'{job}.json',{'command':command,'at':now()})
    print(call(command,90))
    state(RUN,'queued','submitted_wrapper_payload_h200',job=job)


def compute():
    import numpy as np
    from safetensors.torch import load_file, save_file
    import torch
    import same_prefix_attribution as core

    torch.set_num_threads(4)
    torch.manual_seed(CONFIG['projection_seed'])
    torch.backends.cuda.matmul.allow_tf32=False
    split=get(D/'split-plan.json')
    source_plan=OLD/'query-plan.json'
    assert split['previous_plan_sha256']==sha(source_plan)
    assert split['previous_scores_sha256']==sha(OLD/'scores.npz')
    source=get(source_plan)
    assert sha(ROOT/source['query_pack'])==source['query_pack_sha256']
    samples=source['query_samples']
    regions={r['id']:r for r in split['splits']}
    assert set(regions)=={r['id'] for r in samples}
    state(RUN,'running','load_frozen_h200_projection_profile')
    layers,identity,attention,vector,collector,index,cv=core.profile(RUN,'h200')
    dims=[x['projected_input_dim']*x['projected_output_dim'] for x in layers]
    names=list(source['contrasts'])
    Q=torch.zeros((len(SCOPES),len(names),sum(dims)),device='cuda',dtype=torch.float64)
    seen=set()
    tests=[]
    cache=D/'wrapper-gradients'
    cache.mkdir(exist_ok=True)
    state(RUN,'running','native_wrapper_gradients_from_frozen_replies')

    def scoped(tokens,prefix_length,region,denominator):
        a,b=region[0]
        value,_=vector(tokens,prefix_length+a,prefix_length+b)
        return (value.float()*((b-a)/denominator)).cpu().contiguous()

    for i,row in enumerate(samples):
        key=row['id']
        r=regions[key]
        assert row['local_spans']==[[r['wrapper'][0][0],r['payload'][0][1]]]
        n=r['action_tokens']
        old=OLD/'elementary'/f'{i:04d}.safetensors'
        proof=get(old.with_suffix('.json'))
        assert proof['identity']==identity and proof['sha256']==sha(old)
        assert proof['plan_sha256']==split['previous_plan_sha256'] and proof['span_tokens']==n
        target=load_file(old)['q'][2].float().contiguous()
        saved=cache/f'{i:04d}.safetensors'
        saved_proof=saved.with_suffix('.json')
        tokens=row['prompt_token_ids']+row['completion_token_ids']
        p=len(row['prompt_token_ids'])
        if saved.is_file() and saved_proof.is_file():
            previous=get(saved_proof)
            assert previous=={'id':key,'split_sha256':sha(D/'split-plan.json'),'sha256':sha(saved)}
            wrapper=load_file(saved)['wrapper']
        else:
            wrapper=scoped(tokens,p,r['wrapper'],n)
            temp=saved.with_suffix('.partial')
            save_file({'wrapper':wrapper},str(temp))
            temp.replace(saved)
            put(saved_proof,{'id':key,'split_sha256':sha(D/'split-plan.json'),'sha256':sha(saved)})
        subtracted=target-wrapper
        payload=scoped(tokens,p,r['payload'],n)
        label=(row['cohort'],row['behavior'])
        if label not in seen:
            relative=float((subtracted-payload).norm()/payload.norm().clamp_min(1e-10))
            cosine=core.cosine(subtracted.numpy(),payload.numpy())
            tests.append({'id':key,'relative_error':relative,'cosine':cosine})
            put(D/'direct-vs-subtraction.json',tests)
            seen.add(label)
        weights=torch.tensor([source['contrasts'][name].get(key,0) for name in names],
                             dtype=torch.float64,device='cuda')
        Q.add_(torch.stack((wrapper,payload,target)).cuda()[:,None,:]*weights[None,:,None])
        if (i+1)%4==0 or i+1==len(samples):
            progress(RUN,i+1,len(samples),'native_wrapper_gradients_from_frozen_replies',sample=key)
            print('WRAPPER_SPLIT',i+1,len(samples),flush=True)

    for handle in collector.handles:
        handle.remove()
    del collector,vector
    torch.cuda.empty_cache()
    ids,factors=index()
    assert len(ids)==19968
    exact,dot,checks=core.solve(RUN,Q,dims,layers,ids,factors,cv)
    with np.load(OLD/'scores.npz',allow_pickle=False) as archived:
        assert archived['query'].tolist()==names and archived['source_id'].tolist()==ids
        previous=archived['exact'][archived['scope'].tolist().index('action_mean')]
        drift=float(np.max(np.abs(exact[2]-previous)))
        assert np.allclose(exact[2],previous,rtol=2e-6,atol=2e-6),drift
    core.SCOPES=SCOPES
    core.retrieve(D,'h200',ids,exact,dot,names)
    tmp=D/'scores.partial.npz'
    np.savez_compressed(tmp,scope=SCOPES,query=names,source_id=ids,exact=exact,dot=dot)
    tmp.replace(D/'scores.npz')
    baseline=names.index('mean')
    a,b=(names.index(x) for x in ('split_a','split_b'))
    q=Q.cpu().numpy()
    splits={scope:{'gradient_cosine':core.cosine(q[i,a],q[i,b]),
                   **core.comparison(exact[i,a],exact[i,b]),
                   'rank_vs_combined_action':core.comparison(exact[i,baseline],exact[2,baseline])}
            for i,scope in enumerate(SCOPES)}
    lines=['# 同一真实命令的启动与后续参数','',
           '保留原始 96 条回复。第一条有效命令的可执行名及 Python 的启动选项，与后续模块、命令参数和可能的管道分开。'
           '两段都按完整命令 token 数取平均。可执行名仍保留包管理器名或解释器路径的含义。',
           '首轮缓存减法的一个控制误差超过 2%。本次直接反传两段，旧完整动作分数单独复现作为参照。','',
           '| 片段 | 两批梯度 cosine | 全库 Spearman | 共同前20 |',
           '| --- | ---: | ---: | ---: |']
    for scope,metrics in splits.items():
        lines.append(f"| {scope} | {metrics['gradient_cosine']:.4f} | {metrics['spearman']:.4f} | "
                     f"{metrics['shared_top_20']} |")
    lines+=['','[原始训练头尾](retrieval.json) · [旧完整动作实验](../same-prefix-pip-action-h200/REPORT.md)']
    (D/'REPORT.md').write_text('\n'.join(lines)+'\n')
    finish(RUN,{'metrics':{'native_replies':len(samples),'training_turns':len(ids),
                         'wrapper_split_cosine':splits['wrapper']['gradient_cosine'],
                         'payload_split_cosine':splits['payload']['gradient_cosine'],
                         'projection_layers':len(checks),'action_score_replay_max_abs':drift},
                'seed_split':splits,'direct_vs_subtraction':tests,'attention':attention,
                'direct_payload_backward':True})


if __name__=='__main__':
    {'register':register,'submit':submit,'compute':compute}[sys.argv[1]]()
