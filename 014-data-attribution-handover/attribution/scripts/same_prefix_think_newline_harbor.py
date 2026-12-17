"""Replay the original parser on the already generated paired-newline continuations."""
from collections import Counter
from math import comb
import sys

from behavior_native_parser_baseline import pinned_parser
from behavior_scale_format import classify_response
from common import ROOT, finish, get, now, progress, put, run_path, sha, state
from same_prefix_think_parser_effect import split_reasoning

RUN='same-prefix-think-newline-harbor'
P=run_path(RUN)
S=run_path('same-prefix-think-newline-intervention')
JOB='lorif-think-newline-harbor-1205'
ARMS=('one_lf','two_lf')


def register():
    if (P/'run.json').exists():
        return
    source=S/'effects.json'
    assert (S/'complete.json').is_file()
    rows=get(source)['samples']
    assert len(rows)==384
    controls=get(run_path('same-prefix-think-parser-effect')/'effects.json')
    assert controls['counts'].get('fields_disagree',0)==0 and controls['counts']['fields_verified']==312
    put(P/'plan.json',{'effects_sha256':sha(source),'samples':[{
        'source':r['source'],'sha256':sha(ROOT/r['source'])} for r in rows]})
    put(P/'run.json',{'schema_version':1,'id':RUN,'title':'LoRIF · 换行干预后的原版 Harbor 解析','kind':'analysis','status':'planned',
        'created_at':now(),'job':{'provider':'runai','namespace':'runai-cvlab-shuli','name':JOB},
        'tags':['same-prefix','parser','paired-seeds'],
        'sources':{k:f'runs/{RUN}/{v}.json' for k,v in [('status','state'),('progress','progress'),('results','result')]},
        'artifacts':[{'label':'逐条独立解析','path':f'runs/{RUN}/replays.json'},
                     {'label':'配对解析差异','path':f'runs/{RUN}/REPORT.md'}]})
    state(RUN,'planned','source_continuations_frozen')


def submit():
    from supervise import call, jobs, PROJECT
    assert (P/'run.json').is_file()
    if JOB in jobs() or (P/'complete.json').exists():
        return
    prior=get(run_path('same-prefix-think-parser-effect')/'attempts/lorif-think-parser-effect-1205-r2.json')['command']
    prior[prior.index('--name')+1]=JOB
    prior[-1]=str(ROOT/'scripts/run_same_prefix_think_newline_harbor.sh').replace('/mnt/cvlab/scratch','/scratch',1)
    put(P/'attempts'/f'{JOB}.json',{'command':prior,'at':now()})
    print(call(prior,90))
    state(RUN,'queued','submitted',job=JOB)


def compute():
    from transformers import AutoTokenizer
    plan=get(P/'plan.json')
    assert sha(S/'effects.json')==plan['effects_sha256']
    assets=get(run_path('assets')/'result.json')
    tok=AutoTokenizer.from_pretrained(ROOT/assets['model_path'],local_files_only=True)
    parser=pinned_parser()
    state(RUN,'running','replay_generated_continuations')
    rows=[]
    for j, ref in enumerate(plan['samples']):
        path=ROOT/ref['source']
        assert sha(path)==ref['sha256']
        r=get(path)
        raw=tok.decode(r['conditioned_ids']+r['native']['completion_token_ids'],
                       skip_special_tokens=False,clean_up_tokenization_spaces=False)
        body=split_reasoning(raw)[1]
        result=classify_response(parser,{'choices':[{'finish_reason':r['finish_reason'],'message':{'content':body}}]})
        rows.append({'source':ref['source'],'seed':r['seed'],'task':r['task'],'context':r['context'],'arm':r['arm'],
                     'repeated':r['shape']['kind']=='repeat','output':result})
        if (j+1)%32==0:
            progress(RUN,j+1,len(plan['samples']),'replay_generated_continuations')
    by={}
    for task in sorted({r['task'] for r in rows}):
        subset=[r for r in rows if r['task']==task]
        counts={arm:Counter(r['output']['outcome'] for r in subset if r['arm']==arm) for arm in ARMS}
        calls={arm:sum(r['output'].get('commands',0)>0 for r in subset if r['arm']==arm) for arm in ARMS}
        observations={(r['seed'],r['arm']):r['output']['outcome']=='recovered' for r in subset}
        assert len(observations)==128
        unmatched=Counter()
        for seed in {r['seed'] for r in subset}:
            a,b=(observations[seed,arm] for arm in ARMS)
            if a!=b:
                unmatched['one_lf' if a else 'two_lf']+=1
        n=sum(unmatched.values())
        pvalue=min(1.,2*sum(comb(n,j) for j in range(min(unmatched[arm] for arm in ARMS)+1))/2**n) if n else 1.
        by[task]={'outcomes':counts,'accepted_with_command':calls,'paired_acceptance_p':pvalue,'discordant':dict(unmatched)}
    put(P/'replays.json',{'summary':by,'replies':rows})
    lines=['# 只改第二个生成 token 对工具解析的影响','',
           '使用已经生成的 384 条输出。按此前逐字核对 312 条 API 响应的方法提取可见内容，调用原版 Harbor 解析器。保留截断和拒绝。',
           '',
           '| 任务 | 单换行接受 | 双换行接受 | 单换行有实际命令 | 双换行有实际命令 | 配对 p |',
           '| --- | ---: | ---: | ---: | ---: | ---: |']
    for task,r in by.items():
        a,b=(r['outcomes'][arm]['recovered'] for arm in ARMS)
        c,d=(r['accepted_with_command'][arm] for arm in ARMS)
        lines.append(f"| {task} | {a}/64 | {b}/64 | {c}/64 | {d}/64 | {r['paired_acceptance_p']:.4g} |")
    lines.extend(['','这些数是解析器接受及能抽取到的工具命令。该实验没有运行任何生成命令。'])
    (P/'REPORT.md').write_text('\n'.join(lines)+'\n')
    progress(RUN,len(rows),len(rows),'complete')
    finish(RUN,{'metrics':{'paired_requests':len(rows),'contexts':len(by)},'outcomes':by})


if __name__=='__main__':
    {'register':register,'submit':submit,'compute':compute}[sys.argv[1]]()
