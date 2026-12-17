"""Attribute the double- versus single-newline preference at the same generated prefix."""
import math
import sys

from common import CONFIG, ROOT, finish, get, now, progress, put, run_path, sha, state
from repeat_think_shapes import OPEN

RUN='same-prefix-think-newline-token-h200'
JOB='lorif-think-newline-token-1205'
D=run_path(RUN)
CONTROL=run_path('same-prefix-think-newline-intervention')
PRIMARY='jsonl-aggregator'
SCOPES=('newline_choice',)


def register():
    if (D/'run.json').exists():
        return
    source=CONTROL/'plan.json'
    plan={'source_sha256':sha(source),'common_opening_token':OPEN,'positive':271,'negative':198,
          'primary_context':PRIMARY,'other_contexts_are_controls':True}
    put(D/'query-plan.json',plan)
    put(D/'run.json',{'schema_version':1,'id':RUN,'kind':'analysis','status':'planned','created_at':now(),
        'title':'LoRIF · 只给第一个开标签后的换行 token 算分','tags':['lorif','same-prefix','single-token'],
        'parameters':plan,'job':{'provider':'runai','namespace':'runai-cvlab-shuli','name':JOB},
        'sources':{a:f'runs/{RUN}/{b}.json' for a,b in [('status','state'),('progress','progress'),('results','result')]},
        'artifacts':[{'label':a,'path':f'runs/{RUN}/{b}'} for a,b in [
            ('固定目标','query-plan.json'),('原始训练头尾','retrieval.json'),('结果','REPORT.md')]]})
    state(RUN,'planned','second_token_contrast_frozen')


def submit():
    from supervise import call,jobs

    if JOB in jobs() or (D/'complete.json').exists():
        return
    assert (D/'run.json').is_file()
    cmd=get(run_path('top-readback-rest-training')/'attempts/lorif-rest-train-h200-1204.json')['command']
    cmd[cmd.index('--name')+1]=JOB
    cmd[-1]=str(ROOT/'scripts/run_same_prefix_think_newline_token.sh').replace('/mnt/cvlab/scratch','/scratch',1)
    put(D/'attempts'/f'{JOB}.json',{'at':now(),'command':cmd})
    print(call(cmd,90))
    state(RUN,'queued','submitted',job=JOB)


def add_third_token():
    assert (D/'run.json').is_file() and not (D/'complete.json').exists()
    assert not list((D/'attempts').glob('*.json'))
    source=run_path('think-repeat-same-prefix-attribution')/'query-pack.json'
    group=[row for row in get(source)['rows'] if row['task']=='monorepo-changelog-cli'
           and row['panel']=='fresh' and row['shape']['finish']=='stop']
    assert len(group)==45
    assert all(r['prompt_token_ids']==group[0]['prompt_token_ids'] and
               r['completion_token_ids'][:2]==[OPEN,271] for r in group)
    counts={str(token):sum(r['completion_token_ids'][2]==token for r in group) for token in (OPEN,151668)}
    assert counts=={str(OPEN):27,'151668':18}
    q=get(D/'query-plan.json')
    q['third_token']={'source':str(source.relative_to(ROOT)),'sha256':sha(source),'counts':counts,
                      'fixed_generated_prefix':[OPEN,271],'present':OPEN,'comparison':151668}
    put(D/'query-plan.json',q)
    m=get(D/'run.json')
    m['parameters']=q
    extra={'label':'截图前缀的第三个 token 归因','path':f'runs/{RUN}/third-token/retrieval.json'}
    if extra not in m['artifacts']:
        m['artifacts'].append(extra)
    put(D/'run.json',m)


def compute():
    import numpy as np
    import torch
    import same_prefix_attribution as core

    torch.set_num_threads(4)
    torch.manual_seed(CONFIG['projection_seed'])
    torch.backends.cuda.matmul.allow_tf32=False
    assert sha(CONTROL/'plan.json')==get(D/'query-plan.json')['source_sha256']
    plan=get(CONTROL/'plan.json')
    state(RUN,'running','load_h200_and_frozen_prefixes')
    layers,identity,attention,vector,collector,index,cv=core.profile(RUN,'h200')
    dims=[x['projected_input_dim']*x['projected_output_dim'] for x in layers]
    matrix=[]; names=[]; probabilities=[]
    for i,c in enumerate(plan['contexts']):
        ref=ROOT/c['archived_reference']['artifact']
        assert sha(ref)==c['archived_reference']['sha256']
        conditioned=get(ref)['native']['prompt_token_ids']+[OPEN]
        one, lone=vector(conditioned+[198],len(conditioned),len(conditioned)+1)
        two, ltwo=vector(conditioned+[271],len(conditioned),len(conditioned)+1)
        key='mean' if c['task']==PRIMARY else c['task']
        names.extend([key,key+'/two_lf',key+'/one_lf'])
        matrix.extend([two.double()-one.double(),two.double(),one.double()])
        probabilities.append({'task':c['task'],'p_one_lf':math.exp(-lone),'p_two_lf':math.exp(-ltwo)})
        progress(RUN,i+1,len(plan['contexts']),'exact_native_second_token')
    third=get(D/'query-plan.json').get('third_token')
    third_result=None
    if third:
        source=ROOT/third['source']
        assert sha(source)==third['sha256']
        row=next(r for r in get(source)['rows'] if r['task']=='monorepo-changelog-cli')
        conditioned=row['prompt_token_ids']+third['fixed_generated_prefix']
        open_grad,open_loss=vector(conditioned+[third['present']],len(conditioned),len(conditioned)+1)
        close_grad,close_loss=vector(conditioned+[third['comparison']],len(conditioned),len(conditioned)+1)
        names.extend(['monorepo/third','monorepo/third_open','monorepo/third_close'])
        matrix.extend([open_grad.double()-close_grad.double(),open_grad.double(),close_grad.double()])
        third_result={'p_open':math.exp(-open_loss),'p_close':math.exp(-close_loss)}
    for h in collector.handles:
        h.remove()
    del collector,vector
    torch.cuda.empty_cache()
    ids,factors=index()
    exact,dot,checks=core.solve(RUN,torch.stack(matrix).cuda()[None],dims,layers,ids,factors,cv)
    for i in range(0,len(names),3):
        assert np.allclose(exact[0,i],exact[0,i+1]-exact[0,i+2],atol=1e-7)
    np.savez_compressed(D/'scores.partial.npz',scope=SCOPES,query=names,source_id=ids,exact=exact,dot=dot)
    (D/'scores.partial.npz').replace(D/'scores.npz')
    core.SCOPES=SCOPES
    core.retrieve(D,'h200',ids,exact,dot,names)
    if third_result:
        extra=D/'third-token'
        extra.mkdir(exist_ok=True)
        core.retrieve(extra,'h200',ids,exact[:,-3:],dot[:,-3:],['mean','open','close'])
    lines=['# 只对第一个思考开标签后的换行打分','',
           '固定实际输入及第一个已生成的思考开标签。每侧只监督一个 token，分别是双换行 271 和单换行 198。主榜使用实际观察到两种开头的 JSONL 前缀。完整 H200 训练库参与排名。','',
           '| 上下文 | 单换行概率 | 双换行概率 |','| --- | ---: | ---: |']
    for x in probabilities:
        lines.append(f"| {x['task']} | {x['p_one_lf']:.6f} | {x['p_two_lf']:.6f} |")
    if third_result:
        lines.extend(['','截图的 monorepo 前缀固定前两个生成 token。第三个 token 开标签概率 '
                      f"{third_result['p_open']:.6f}，闭标签概率 {third_result['p_close']:.6f}。"
                      '该差分的真实训练头尾单独保存。'])
    (D/'REPORT.md').write_text('\n'.join(lines)+'\n')
    finish(RUN,{'metrics':{'training_turns':len(ids),'contexts':len(probabilities),'layers':len(checks)},
                'identity':identity,'probabilities':probabilities,'third_token':third_result,'attention':attention})


if __name__=='__main__':
    {'register':register,'submit':submit,'compute':compute,'add-third':add_third_token}[sys.argv[1]]()
