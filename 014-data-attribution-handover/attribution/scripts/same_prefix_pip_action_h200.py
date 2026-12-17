"""Compare full native replies and the first meaningful action on the same sampled pairs."""
import sys

from behavior_native_tokens import native_token_pair
from common import CONFIG, ROOT, finish, get, now, progress, put, run_path, sha, state
from same_prefix_query import register

RUN = 'same-prefix-pip-action-h200'
PACK = 'runs/same-prefix-pip-action-panel/query-pack.json'
DEST = run_path(RUN)
SCOPES = ('full','action_original_denominator','action_mean')


def submit():
    from supervise import call, jobs

    m = get(DEST / 'run.json')
    job = m['job']['name']
    if job in jobs() or (DEST/'complete.json').exists():
        return
    command = get(run_path('top-readback-rest-training') /
                  'attempts/lorif-rest-train-h200-1204.json')['command']
    command[command.index('--name')+1] = job
    command[-1] = str(ROOT/'scripts/run_same_prefix_pip_action.sh').replace('/mnt/cvlab/scratch','/scratch',1)
    put(DEST/'attempts'/f'{job}.json',{'command':command,'at':now()})
    print(call(command,90))
    state(RUN,'queued','submitted_action_comparison',job=job)


def compute():
    import numpy as np
    from safetensors.torch import load_file, save_file
    import torch
    import same_prefix_attribution as core

    torch.set_num_threads(4)
    torch.manual_seed(CONFIG['projection_seed'])
    torch.backends.cuda.matmul.allow_tf32 = False
    plan=get(DEST/'query-plan.json')
    assert sha(ROOT/plan['query_pack']) == plan['query_pack_sha256']
    plan_sha=sha(DEST/'query-plan.json')
    state(RUN,'running','load_frozen_h200_profile')
    layers,identity,attention,vector,collector,index,cv=core.profile(RUN,'h200')
    dims=[row['projected_input_dim']*row['projected_output_dim'] for row in layers]
    names=list(plan['contrasts'])
    accumulated=torch.zeros((len(SCOPES),len(names),sum(dims)),device='cuda',dtype=torch.float64)
    samples=plan['query_samples']
    directory=DEST/'elementary'
    directory.mkdir(exist_ok=True)
    state(RUN,'running','full_and_action_native_gradients')
    for i,row in enumerate(samples):
        path=ROOT/row['source']
        assert sha(path)==row['source_sha256']
        p,c=native_token_pair(get(path)['native'],path)
        assert (p,c)==(row['prompt_token_ids'],row['completion_token_ids'])
        target=[]; prev=0
        for a,b in row['local_spans']:
            assert prev<=a<b<=len(c)
            target.append((a+len(p),b+len(p)))
            prev=b
        n=sum(b-a for a,b in target)
        assert n>0
        saved=directory/f'{i:04d}.safetensors'
        proof=saved.with_suffix('.json')
        if saved.is_file() and proof.is_file():
            stamp=get(proof)
            assert stamp['plan_sha256']==plan_sha and stamp['sha256']==sha(saved) and stamp['identity']==identity
            q=load_file(saved)['q']
        else:
            ids=p+c
            full,nll=vector(ids,len(p),len(ids))
            action=torch.zeros_like(full)
            for a,b in target:
                vec,_=vector(ids,a,b)
                action.add_(vec,alpha=(b-a)/n)
            q=torch.stack((full,action*(n/len(c)),action)).float().contiguous()
            assert torch.isfinite(q).all().item()
            tmp=saved.with_suffix('.partial')
            save_file({'q':q},str(tmp))
            tmp.replace(saved)
            put(proof,{'plan_sha256':plan_sha,'sha256':sha(saved),'identity':identity,'nll':nll,'span_tokens':n})
        weights=torch.tensor([plan['contrasts'][k].get(row['id'],0) for k in names],
                             dtype=torch.float64,device='cuda')
        accumulated.add_(weights[None,:,None] * q.cuda()[:,None,:])
        if (i+1)%4==0 or i+1==len(samples):
            progress(RUN,i+1,len(samples),'full_and_action_native_gradients',sample=row['id'])
            print('ACTION_SCOPE_GRADIENT',i+1,len(samples),flush=True)
    for h in collector.handles:
        h.remove()
    del vector,collector
    torch.cuda.empty_cache()
    ids,factors=index()
    exact,dot,checks=core.solve(RUN,accumulated,dims,layers,ids,factors,cv)
    a,b=(names.index(k) for k in ('split_a','split_b'))
    pairs=accumulated.cpu().numpy()
    splits={scope:{'gradient_cosine':core.cosine(pairs[j,a],pairs[j,b]),
                   **core.comparison(exact[j,a],exact[j,b])}
            for j,scope in enumerate(SCOPES)}
    tmp=DEST/'scores.partial.npz'
    np.savez_compressed(tmp,scope=SCOPES,query=names,source_id=ids,exact=exact,dot=dot)
    tmp.replace(DEST/'scores.npz')
    core.SCOPES=SCOPES
    core.retrieve(DEST,'h200',ids,exact,dot,names)
    lines=['# 同一 pip 故障前缀的完整回复与首个实际动作',
           '',
           f'使用同一批预先固定的 {len(samples)} 条原生完整回复。首个有意义的 shell 命令在原 JSON 命令字段的 token 上定位。两侧均使用同一取法。',
           '三种方式分别给完整回复全部 token 权重、给命令 token 原本在完整回复的权重、以及直接在命令自身 token 内取平均。',
           '',
           '| 方式 | 独立批梯度 cosine | 全库 Spearman | 共同前20 |',
           '| --- | ---: | ---: | ---: |']
    for scope,x in splits.items():
        lines.append(f"| {scope} | {x['gradient_cosine']:.4f} | {x['spearman']:.4f} | {x['shared_top_20']} |")
    lines+=['','[全库原始头尾训练 turn](retrieval.json)']
    (DEST/'REPORT.md').write_text('\n'.join(lines)+'\n')
    finish(RUN,{'metrics':{'native_replies':len(samples),'training_turns':len(ids),'projection_layers':len(checks),
                          'action_mean_split_cosine':splits['action_mean']['gradient_cosine']},
                'identity':identity,'attention':attention,'seed_split':splits})


if __name__=='__main__':
    {'register':lambda: register(RUN,PACK,'h200'),'submit':submit,'compute':compute}[sys.argv[1]]()
