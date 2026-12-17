"""Score-blind readback from real, benign TB-dev evaluations by an external checkpoint."""
import json,re,hashlib,sys
from collections import defaultdict,Counter
from pathlib import Path
from common import ROOT,CONFIG,get,put,run_path,sha,state,progress,finish,now
R='external-observation-pairs';D=run_path(R);EP=ROOT.parent/'010-ota-full70-r4'
TR=EP/'runs/probe';INSTR=ROOT.parent/'009-ota-environment-resampling/assets/dev'
SAFE_IDS=set('0c5c 0e07 1a87 1c67 1d7a 3dd9 531e 67d8 6920 82c3 855e 8fd8 9491 9a05 bd1e c3e5 c725 caf7 cb5b cf79 d0dd d84d d8d9 e1f1 e803 e81b f194 f4c9'.split())
SAFE_NAMES=set('amuse-install broken-python flood-monitoring-basic gomoku-planner hydra-debug-slurm-mode jq-data-processing jsonl-aggregator log-summary mlflow-register mnist-learning-fix pandas-etl pandas-sql-query png-generation recover-accuracy-log schedule-vacation sparql-professors-universities vimscript-vim-quine'.split())
PROMPT=re.compile(r'(?P<who>(?:[a-zA-Z0-9_.-]+@[a-zA-Z0-9_.-]+)):(?P<cwd>/[^\n#$]*?|~(?:/[^\n#$]*?)?)(?:#|\$)\s*')
ANSI=re.compile(r'\x1b\[[0-9;?]*[A-Za-z]')
def digest(*xs):return hashlib.sha256(json.dumps(xs,sort_keys=True,ensure_ascii=False,separators=(',',':')).encode()).hexdigest()
def ok_task(t):return t in SAFE_NAMES or t[:4] in SAFE_IDS

def register(submit=None):
    if not (D/'run.json').exists():
        put(D/'run.json',{'schema_version':1,'id':R,'title':'实际外部 TB 轨迹 · 相同命令后环境观察与真实下一步','created_at':now(),'kind':'analysis','status':'planned',
         'parameters':{'source_run':'010-ota-full70-r4/runs/probe','external_actor':'ota-resample-sft-epoch1','safe_task_allowlist':sorted(SAFE_IDS|SAFE_NAMES),
          'eligibility':'same full literal prior command batch incl duration; same observed starting/end cwd; same raw protocol header; distinct observed terminal body and next action at verified real turns',
          'model_pre':'b968826d9c46dd6066d109eabc6255188de91218','model_post':CONFIG['model_revision']},
         'sources':{k:f'runs/{R}/{v}.json' for k,v in [('results','result'),('status','state'),('progress','progress')]},
         'artifacts':[{'label':'事前筛选和损失口径','path':f'runs/{R}/PROTOCOL.md'},{'label':'覆盖、去重和题面重复风险','path':f'runs/{R}/screen.json'},
                      {'label':'逐题实际差异和效应','path':f'runs/{R}/task-scores.json'},{'label':'结论与适用范围','path':f'runs/{R}/REPORT.md'}]})
        state(R,'planned','registered_before_pair_selection')
        (D/'PROTOCOL.md').write_text('''只读既存模型产生的原始消息和真实终端回执，不执行命令。不对安全或访问控制任务取数。010 的参考策略是另一个 Qwen3-8B SFT checkpoint。教师强制对比对象为同一词表的训练前 Qwen3-8B 和 ColdStart SFT，双方使用相同输入 ID。选择时不读取模型损失或轨迹 reward。若单个类别有至少六道可配对的不同题即开展一张 H200 验证。优先同试次，不足则跨同题四次独立采样作为主要外部面板。同/跨两类分别报告，不叠加冒充独立题数。每题每类最多一个由固定哈希抽取的配对。\\n\\n严格匹配上一实际整个命令批——包括逐条 keystrokes 原字串、duration 和额外命令参数，以及实际轨迹内前后工作目录。必须能在 ATIF 对上已执行批、工具回执和当前可见回复（旧 harness 的自动重试/总结不强行重建）。当前前缀为真实 API messages，目标来自真实 API response 的可见和独立推理通道。host 标记随试次改变，比较时仅把 donor 的 shell 提示符 hostname 替换成 recipient 的原 hostname。筛选英文词差异至少3、Jaccard≤.95、长度比在 0.25–4，先归一化提示符、时间和终端颜色，排除无输出、纯宿主和纯计时变化。另收集每题独立 instruction 与9,437条公开冷启动 SFT 任务的规范化精确/近似文本重合。\\n\\n主指标是配对双向、每题等权的“错配真实观察减正确观察”的平均每 token NLL，分别对思考与命令。另作既有等长边界控制，单列不直接复制任一输出连续三个 token 的位置。当前回复内 thought、analysis 与 plan 可给出下一动作提示，因此额外比较只保留当前命令等价 JSON 时的同一真实命令，以及两个真实后续命令的相对偏好。此项受控读取并非原生生成成功率。'''.replace('\\n','\n'))
    if not submit:return
    from supervise import jobs,call
    name='lorif-tbexternal-'+submit+'-1204';mode='screen' if submit=='cpu' else 'score'
    if submit=='cpu':
        cmd=get(run_path('behavior-scale-comparison')/'attempts/lorif-scale-final-figure-cpu-1203.json')['command']
        cmd[-1]=str(ROOT/'scripts/external_observation_pairs.py').replace('/mnt/cvlab/scratch','/scratch',1);cmd.append(mode)
    else:
        assert get(D/'screen.json')['eligible_for_gpu']
        cmd=get(run_path('behavior-scale-equivalent-attribution')/'attempts/lorif-equivalent-h200-1203.json')['command']
        cmd[-1]=str(ROOT/'scripts/run_reasoning_audit.sh').replace('/mnt/cvlab/scratch','/scratch',1)
        cmd.extend([R,'external_observation_model.py','compute'])
    cmd[cmd.index('--name')+1]=name
    m=get(D/'run.json');m['job']={'provider':'runai','namespace':'runai-cvlab-shuli','name':name};put(D/'run.json',m)
    if name not in jobs() and not (D/'complete.json').exists():
        put(D/'attempts'/f'{name}.json',{'at':now(),'command':cmd});print(call(cmd,90));state(R,'queued','submitted_'+mode,job=name)

ALLOW_LONG_NEXT=False
def commands_exact(text,previous=True):
    from sft_thought_segments import segments
    _,obj=segments(text)
    if not obj or not obj['commands'] or (previous and len(obj['commands'])>4):return None
    fields=obj['commands']
    if any(not isinstance(row,dict) or not isinstance(row.get('keystrokes'),str) or not row['keystrokes'].strip() for row in fields):return None
    if previous and (sum(len(row['keystrokes']) for row in fields)>1600 or any(row['keystrokes'].strip() in ('C-c','C-m','C-l','C-d') for row in fields)):return None
    return json.dumps(fields,ensure_ascii=False,sort_keys=True,separators=(',',':'))

def tokens(s):
    s=ANSI.sub('',s)
    s=PROMPT.sub(' ',s)
    s=re.sub(r'\b(?:\d\d:\d\d(?::\d\d)?(?:\.\d+)?|\d{4}-\d\d-\d\d)\b',' ',s)
    s=re.sub(r'\b(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)\s+\d{1,2}\b',' ',s,flags=re.I)
    s=re.sub(r'\b(?:in |took )\d+(?:\.\d+)?(?:s|ms| seconds)?\b',' ',s,flags=re.I)
    return set(re.findall(r'\w+|[^\w\s]',s.lower()))

def lookup_trajectory(root):
    from sft_thought_segments import observation
    res=defaultdict(list)
    for f in sorted(root.glob('trajectory*.json')):
        if 'summarization' in f.name:continue
        try:steps=get(f)['steps']
        except (KeyError,ValueError):continue
        for cur,nxt in zip(steps,steps[1:]):
            if cur.get('source')!='agent' or nxt.get('source')!='agent':continue
            raw=cur.get('message') or '';k=commands_exact(raw)
            if not k:continue
            for receipt in (cur.get('observation') or {}).get('results',[]):
                s=receipt.get('content','')
                if not isinstance(s,str) or not observation(s):continue
                res[(k,digest(s),digest(nxt.get('message','')))].append((str(f.relative_to(EP)),cur['step_id'],nxt['step_id']))
    return res

def read_trial(row,counts):
    from sft_thought_segments import observation,segments
    from behavior_scale_build_plan import target_render
    root=EP/row['agent_dir'];known=lookup_trajectory(root);selected=[]
    for f in sorted((root/'probe-calls').glob('call-*.json')):
        counts['api_calls']+=1
        try:raw=get(f);msg=raw['request']['messages'];choice=raw['response']['choices'][0];m=choice['message']
        except (KeyError,ValueError,IndexError):continue
        if choice.get('finish_reason')!='stop' or len(msg)<3 or [x.get('role') for x in msg[-2:]]!=['assistant','user']:continue
        obs=observation(msg[-1].get('content') or '');k=commands_exact(msg[-2].get('content') or '')
        text=m.get('content') or ''
        if not obs or not k or not text.strip():continue
        proof=known.get((k,digest(msg[-1]['content']),digest(text)))
        if not proof:continue
        counts['trace_verified']+=1;head,body=obs
        if not 50<=len(body)<=18000 or sum(len(x.get('content') or '') for x in msg)>55000:continue
        prompts=list(PROMPT.finditer(ANSI.sub('',body)))
        if not prompts:continue
        preceding=list(PROMPT.finditer(ANSI.sub('',msg[-3].get('content',''))))
        if preceding:initial=preceding[-1]['cwd'].strip()
        else:
            tail=ANSI.sub('',body)[prompts[0].end():].lstrip()
            line=json.loads(k)[0]['keystrokes'].strip().splitlines()[0].strip()
            if not tail.startswith(line):continue
            initial=prompts[0]['cwd'].strip()
        ending=prompts[-1]['cwd'].strip()
        if not initial or not ending:continue
        target,_,render=target_render(m);sp,obj=segments(target)
        if not obj or not all(any(t==g and b-a>=(20 if g=='thought' else 1) for t,a,b in sp) for g in ['thought','analysis','plan','command']):continue
        nk=commands_exact(target,previous=not ALLOW_LONG_NEXT)
        if not nk:continue
        counts['eligible_rows']+=1
        selected.append({'trial':row['id'],'repeat':row['repeat'],'seed':row['seed'],'task':row['task'],'call':f.name,
          'file':str(f.relative_to(EP)),'command':k,'next_command':nk,'header':head,'body':body,'initial':initial,'ending':ending,
          'words':tokens(body),'hostname':prompts[-1]['who'],'target':target,'proof':proof,'render':render})
    return selected


def common_words(txt):
    pat=r'[a-z0-9_]+'
    return re.findall(pat,txt.lower())
def grams(txt):
    words=common_words(txt)
    return {tuple(words[i:i+5]) for i in range(max(0,len(words)-4))}
def safety_task_clusters(tasks):
    parent={t:t for t in tasks}
    def root(k):
        while parent[k]!=k:k=parent[k]
        return k
    texts={t:(INSTR/t/'instruction.md').read_text() for t in tasks}
    gs={t:grams(v) for t,v in texts.items()}
    for a in sorted(tasks):
        for b in sorted(tasks):
            if a<b and gs[a] and len(gs[a]&gs[b])/len(gs[a]|gs[b])>=.9:parent[root(b)]=root(a)
    return texts,gs,{t:root(t) for t in tasks}

def duplicates(txts,gs):
    import pyarrow.parquet as pq
    idx=defaultdict(set)
    for t,v in gs.items():
        for word in v:idx[word].add(t)
    result={t:{'max_jaccard':0.,'max_coverage_of_benchmark':0.,'closest_row':None,'exact':False} for t in txts}
    n=0
    for x in get(run_path('assets')/'result.json')['dataset_files']:
        path=ROOT/x['path'];assert sha(path)==x['sha256']
        for batch in pq.ParquetFile(path).iter_batches(batch_size=64,columns=['conversations']):
            for ms in batch.column(0).to_pylist():
                u=next((m['content'] for m in ms if m['role']=='user'),'')
                if 'Task Description:' in u:u=u.rsplit('Task Description:',1)[-1]
                for suffix in ('Current terminal state:', 'Current screen:'):
                    if suffix in u:u=u.split(suffix,1)[0]
                v=grams(u);matched=Counter()
                for g in v:
                    for t in idx.get(g,()):matched[t]+=1
                for t,num in matched.items():
                    rec=result[t];j=num/(len(gs[t])+len(v)-num);coverage=num/len(gs[t])
                    if j>rec['max_jaccard']:rec.update(max_jaccard=j,closest_row=n)
                    rec['max_coverage_of_benchmark']=max(rec['max_coverage_of_benchmark'],coverage)
                    if common_words(u)==common_words(txts[t]):rec['exact']=True
                n+=1
    assert n==9437
    return result

def pair_records(rows):
    bins=defaultdict(list)
    for r in rows:bins[(r['command'],r['header'],r['initial'],r['ending'])].append(r)
    winners={};ct=Counter();nextkeys={}
    for arr in bins.values():
        for i,a in enumerate(arr):
            ka=tuple(cmd['keystrokes'].strip() for cmd in json.loads(a['next_command']))
            for b in arr[i+1:]:
                if a['trial']==b['trial'] and a['call']==b['call']:continue
                kb=tuple(cmd['keystrokes'].strip() for cmd in json.loads(b['next_command']))
                if ka==kb or a['target']==b['target']:continue
                ratio=(len(a['body'])+1)/(len(b['body'])+1)
                if not .25<=ratio<=4.:continue
                x,y=a['words'],b['words']
                if len(x^y)<3 or not x|y or len(x&y)/len(x|y)>.95:continue
                kind='within' if a['trial']==b['trial'] else 'cross'
                key=digest('external-pair-v1-1205',a['file'],b['file'])
                ct[kind]+=1
                if kind not in winners or key<winners[kind][0]:winners[kind]=(key,a,b)
    return ct,winners

def screen():
    state(R,'running','verify_external_task_histories_blind');raw=get(TR/'result.json')['records']
    assert len(raw)==280 and get(TR/'plan.json')['served_model']=='ota-resample-sft-epoch1'
    grouped=defaultdict(list)
    for item in raw:
        if ok_task(item['task']):grouped[item['task']].append(item)
    tasks=sorted(grouped);texts,gs,cluster=safety_task_clusters(tasks)
    records=[];counts=Counter();per={};pos=0
    for t,items in grouped.items():
        rows=[];cc=Counter()
        for trial in items:rows+=read_trial(trial,cc)
        totals,matched=pair_records(rows);per[t]={'trials':len(items),**cc,'within_pairs':totals['within'],'cross_pairs':totals['cross']}
        counts.update(cc)
        for kind,(key,a,b) in matched.items():
            pair=[]
            for v in (a,b):
                f=EP/v['file'];data=get(f)
                pre=[{'role':m['role'],'content':m['content']} for m in data['request']['messages']]
                pr=v['proof'][0]
                rec={k:z for k,z in v.items() if k not in ('words','proof','command','next_command')}
                rec.update(prefix=pre,source_sha256=sha(f),request_messages_sha256=digest(pre),receipt_sha256=digest(pre[-1]['content']),
                          previous_command_sha256=digest(a['command']),next_command=json.loads(v['next_command']),trace_file=pr[0],
                          previous_trace_step=pr[1],next_trace_step=pr[2],trace_sha256=sha(EP/pr[0]),
                          target_sha256=digest(v['target']))
                pair.append(rec)
            records.append({'pool':kind,'task':t,'cluster':cluster[t],'selection':key,'group':t,'pair':pair,
                            'previous_command':json.loads(a['command']),'cwd_before':a['initial'],'cwd_after':a['ending'],'matched_raw_header':a['header'],
                            'jaccard':len(a['words']&b['words'])/len(a['words']|b['words']),'instruction_sha256':sha(INSTR/t/'instruction.md')})
        pos+=1;progress(R,pos,len(tasks),'frozen_strict_pair_census')
    dup=duplicates(texts,gs)
    # Deduplicate almost identical benchmark tasks before assessing amount of evidence; do not use model scores.
    pools={}
    for group in ['within','cross']:
        best={}
        for r in records:
            if r['pool']!=group:continue
            c=r['cluster']
            if c not in best or r['selection']<best[c]['selection']:best[c]=r
        pools[group]=sorted(best.values(),key=lambda x:x['selection'])
    n={k:len(v) for k,v in pools.items()}
    put(D/'pairs.json',pools)
    result={'metrics':{'benchmark_tasks':70,'source_trials':280,'allowed_benign_tasks':len(tasks),'allowed_trials':sum(map(len,grouped.values())),
            **dict(counts),'within_task_pairs':n['within'],'cross_task_pairs':n['cross']},
            'per_task':per,'task_to_near_duplicate_cluster':cluster,
            'sft_instruction_overlap':dup,'source_model':'ota-resample-sft-epoch1','source_plan_sha256':sha(TR/'plan.json'),'source_result_sha256':sha(TR/'result.json'),
            'eligible_for_gpu':max(n.values())>=6,'primary_panel':'within' if n['within']>=6 else 'cross'}
    put(D/'screen.json',result);print(result['metrics'],flush=True)
    if not result['eligible_for_gpu']:
        (D/'REPORT.md').write_text('严格筛查后，独立有效任务不足预注册的六题。跨试次与同试次的真实数量见 screen.json。没有计算新的模型概率。\\n')
        finish(R,{'metrics':result['metrics'],'status':'insufficient_independent_tasks','report':'REPORT.md'})
    else:state(R,'planned','pairs_frozen_waiting_h200')
if __name__=='__main__':
    if sys.argv[1]=='register':register(sys.argv[2] if len(sys.argv)>2 else None)
    else:screen()

