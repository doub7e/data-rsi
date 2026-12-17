"""External confirmation with raw 010 histories and separately labelled ATIF-only 002 histories."""
import json,os,re,sys,hashlib
from pathlib import Path
from collections import Counter,defaultdict
from common import ROOT,get,put,run_path,sha,now,state,progress,finish
import external_observation_pairs as screen
R='external-observation-confirm';D=run_path(R)
BASE002=next(ROOT.parent.glob('002-*'));J002=BASE002/'runs/eval-native-10k-20261031/jobs'
SAFE_TB=screen.SAFE_NAMES|set('csv-json-jsonl-merger bash-log-processor-fix basic-message-queue california-housing-api convolutional-layers etl_checkpoint_resume_bug fix_async_worker_queue floor-plan-geometry game-of-stones grpc-plant-position-server html-index-analysis iris-dataset-classification maven-slf4j-conflict battery-charging-optimization book-portfolio-analysis bracket-sequence-restoration build-system-task-ordering grid-pathfinding word-derangement-mapping permutation-construction-100k'.split())
def register(mode=None):
    if not (D/'run.json').exists():
        src=get(screen.D/'run.json');src.update(id=R,title='训练外真实终端观察 · 010 原消息与 002 TBLite 外部补充',created_at=now(),status='planned')
        src.pop('job',None)
        src['parameters']={'parent':screen.D.name,'primary':'matched literal previous command and duration, same start/end cwd, different real output and distinct next keystrokes; no extra restriction on length of NEXT action',
          'sources':'010 raw API + ATIF agreement and supplementary 002 TBLite raw ATIF only, separate panels','safe_002_task_names':sorted(SAFE_TB),
          'source_coverage_threshold':'one source/within-or-cross stratum with at least six task clusters; separate short strata descriptively'}
        src['sources']={k:f'runs/{R}/{v}.json' for k,v in [('status','state'),('results','result'),('progress','progress')]}
        src['artifacts']=[{'label':'筛选口径与局限','path':f'runs/{R}/PROTOCOL.md'},{'label':'两来源各自分母','path':f'runs/{R}/screen.json'},
            {'label':'任务等权结果','path':f'runs/{R}/task-scores.json'},{'label':'独立任务验证','path':f'runs/{R}/REPORT.md'}]
        put(D/'run.json',src);state(R,'planned','registered_before_extended_screen')
        (D/'PROTOCOL.md').write_text('首轮严格 010 筛查实际也对下一次动作施加了前次命令的四条/1600字限制，留下5个同试次任务和1个跨试次任务。此扩展保留原结果和原来的所有前命令、工作目录、动作差异、header、词差与长度条件，仅按原分析意图解除对下一步长度的额外误限。另扫描002中事先列出的良性TBLite任务，抽取未见总结工件的连续ATIF消息；没有原始API请求时只能核实日志中的真实消息和工具结果，不能证明历史序列化完全一致，所以单列来源。禁止跨 checkpoint 拼接同一个配对。模型分数不可见时每类每题按固定哈希选择一对，近重复题面合为一源。分词后排除不能构造等长比较的例子，另报分母。源与同/跨试次四个类别任何一个至少6个不同任务才提交H200。初版预设等长观察交换、非复制词、同时比较两种真实下一动作、按题等权等口径全部保留。\\n')
    if not mode:return
    from supervise import jobs,call
    name='lorif-tbconfirm-'+mode+('-1204-r2' if mode=='cpu' else '-1204')
    if mode=='cpu':
        c=get(run_path('behavior-scale-comparison')/'attempts/lorif-scale-final-figure-cpu-1203.json')['command']
        c[-1]=str(ROOT/'scripts/external_observation_extension.py').replace('/mnt/cvlab/scratch','/scratch',1);c.append('screen')
    else:
        assert get(D/'screen.json')['eligible_for_gpu']
        c=get(run_path('behavior-scale-equivalent-attribution')/'attempts/lorif-equivalent-h200-1203.json')['command']
        c[-1]=str(ROOT/'scripts/run_reasoning_audit.sh').replace('/mnt/cvlab/scratch','/scratch',1);c.extend([R,'external_observation_extension.py','compute'])
    c[c.index('--name')+1]=name
    m=get(D/'run.json');m['job']={'provider':'runai','namespace':'runai-cvlab-shuli','name':name};put(D/'run.json',m)
    if name not in jobs() and not (D/'complete.json').exists():
        put(D/'attempts'/f'{name}.json',{'at':now(),'command':c});print(call(c,90));state(R,'queued','submitted_'+mode,job=name)

def tblite(path,task,trial,counts):
    from sft_thought_segments import observation,segments
    from behavior_scale_build_plan import target_render
    d=path.parent
    if len(list(d.glob('trajectory*.json')))!=1:
        counts['split_or_summary_trace_exclusions']+=1;return []
    data=get(path);steps=data.get('steps') or [];counts['trajectory_steps_read']+=len(steps)
    if not steps or steps[0].get('source')!='user':return []
    history=[{'role':'user','content':steps[0]['message']}];prev=None;prev_raw=None;prev_older=None;out=[]
    for step in steps[1:]:
        if step.get('source')!='agent':break
        raw=step.get('message') or '';reason=step.get('reasoning_content') or ''
        if len(history)>=3 and raw.strip() and prev_raw is not None and prev and prev_older is not None and sum(len(m['content']) for m in history)<=55000:
            ob=observation(prev_raw)
            if ob and 50<=len(ob[1])<=18000:
                h,b=ob;k=screen.commands_exact(prev['message'] or '')
                prompts=list(screen.PROMPT.finditer(screen.ANSI.sub('',b)))
                before=list(screen.PROMPT.finditer(screen.ANSI.sub('',prev_older)))
                if k and prompts:
                    first=before[-1]['cwd'].strip() if before else None
                    if not first:
                        firstline=json.loads(k)[0]['keystrokes'].strip().splitlines()[0].strip()
                        if screen.ANSI.sub('',b)[prompts[0].end():].lstrip().startswith(firstline):first=prompts[0]['cwd'].strip()
                    target,_,render=target_render({'content':raw,'reasoning_content':reason});sp,obj=segments(target)
                    nextk=screen.commands_exact(target,previous=False)
                    if first and obj and nextk and all(any(t==g and b-a>=(20 if g=='thought' else 1) for t,a,b in sp) for g in ['thought','analysis','plan','command']):
                        counts['eligible_rows']+=1
                        out.append({'trial':trial,'repeat':int(trial.split('/')[0][-1]),'seed':None,'task':task,'call':str(step['step_id']),
                            'file':os.path.relpath(path,screen.EP),'command':k,'next_command':nextk,'header':h,'body':b,
                            'initial':first,'ending':prompts[-1]['cwd'].strip(),'words':screen.tokens(b),
                            'hostname':prompts[-1]['who'],'target':target,'prefix':list(history),
                            'proof':[(os.path.relpath(path,screen.EP),prev['step_id'],step['step_id'])],'render':render})
        rec=(step.get('observation') or {}).get('results',[])
        if len(rec)!=1 or not isinstance(rec[0].get('content'),str):break
        prev_older=history[-1]['content']
        prev=step;prev_raw=rec[0]['content'];history.extend([{'role':'assistant','content':raw},{'role':'user','content':prev_raw}])
    return out

def do_screen():
    screen.ALLOW_LONG_NEXT=True
    st=get(screen.D/'screen.json');initial=get(screen.TR/'result.json')['records']
    bank=defaultdict(list);counts=defaultdict(Counter);per={'010':{},'002':{}}
    for r in initial:
        if screen.ok_task(r['task']):bank[r['task']].append(r)
    txt={};gr={};group={};input_n=Counter();candidates=[]
    def materialize(source,t,rows,cc,trial_n):
        stat,winners=screen.pair_records(rows);counts[source].update(cc);counts[source]['trials']+=trial_n
        per[source][t]={'trials':trial_n,**cc,**stat}
        for subtype,(hashkey,a,b) in winners.items():
            kind=source+'_'+subtype;records=[]
            for v in (a,b):
                f=screen.EP/v['file']
                if source=='010':
                    mm=get(f)['request']['messages'];pre=[{'role':m['role'],'content':m['content']} for m in mm]
                else:pre=v['prefix']
                rec={k:z for k,z in v.items() if k not in ('words','proof','command','next_command','prefix')}
                link=v['proof'][0]
                rec.update(prefix=pre,source_sha256=sha(f),request_messages_sha256=screen.digest(pre),receipt_sha256=screen.digest(pre[-1]['content']),
                    previous_command_sha256=screen.digest(a['command']),next_command=json.loads(v['next_command']),
                    trace_file=link[0],previous_trace_step=link[1],next_trace_step=link[2],trace_sha256=sha(screen.EP/link[0]),target_sha256=screen.digest(v['target']))
                records.append(rec)
            candidates.append({'pool':kind,'task':t,'selection':hashkey,'group':t,'external_source':source,'pair':records,
                'previous_command':json.loads(a['command']),'cwd_before':a['initial'],'cwd_after':a['ending'],'matched_raw_header':a['header'],
                'jaccard':len(a['words']&b['words'])/len(a['words']|b['words']),'instruction_sha256':hashlib.sha256(txt[(source,t)].encode()).hexdigest()})
    state(R,'running','read_010_raw_api_and_executed_trace')
    for j,(t,items) in enumerate(bank.items()):
        txt['010',t]=(screen.INSTR/t/'instruction.md').read_text();rr=[];cc=Counter()
        for trial in items:rr.extend(screen.read_trial(trial,cc))
        materialize('010',t,rr,cc,len(items));progress(R,j+1,len(bank),'010_tasks')
    state(R,'running','read_002_tBlite_contiguous_atif')
    jobs=defaultdict(list)
    for repeat in sorted(J002.glob('tblite-repeat-*')):
        for trial in sorted(repeat.iterdir()):
            if not trial.is_dir():continue
            task=trial.name.split('__')[0]
            if task not in SAFE_TB:continue
            paths=sorted(trial.glob('attempts/*/agent/trajectory.json'))
            if paths:jobs[task].append((repeat.name+'/'+trial.name,paths[-1]))
    for j,(t,paths) in enumerate(jobs.items()):
        instruction=(BASE002/'eval/benchmarks/raw/tblite'/t/'instruction.md')
        if not instruction.exists():continue
        txt['002',t]=instruction.read_text();rr=[];cc=Counter()
        for trial,path in paths:rr.extend(tblite(path,t,trial,cc))
        materialize('002',t,rr,cc,len(paths));progress(R,j+1,len(jobs),'002_tasks')
    ids={a+'__'+b:v for (a,b),v in txt.items()};ng={k:screen.grams(v) for k,v in ids.items()}
    dupe=screen.duplicates(ids,ng);parent={k:k for k in ids}
    def root(k):
        while k!=parent[k]:k=parent[k]
        return k
    for a in sorted(ids):
        for b in sorted(ids):
            if a<b and ng[a] and len(ng[a]&ng[b])/len(ng[a]|ng[b])>=.90:parent[root(b)]=root(a)
    groups={}
    for source in ['010','002']:
        for ct in ['within','cross']:
            kind=source+'_'+ct;seen={}
            for row in candidates:
                if row['pool']!=kind:continue
                cl=root(source+'__'+row['task']);row['cluster']=cl
                if cl not in seen or row['selection']<seen[cl]['selection']:seen[cl]=row
            groups[kind]=sorted(seen.values(),key=lambda r:r['selection'])
    ns={k:len(v) for k,v in groups.items()};suff=max(ns.values())>=6
    put(D/'pairs.json',groups);put(D/'screen.json',{'metrics':{'allowed_benign_tasks':len(ids),'allowed_trials':sum(c['trials'] for c in counts.values()),'within_task_pairs':ns['010_within']+ns['002_within'],'cross_task_pairs':ns['010_cross']+ns['002_cross'],**ns},
        'counts_by_checkpoint':dict(counts),'trial_task_pair_counts':per,'training_duplicate_risk':dupe,'sft_instruction_overlap':dupe,'task_clusters':{k:root(k) for k in ids},
        'eligible_for_gpu':suff,'same_initial_010':st['metrics'],'data_provenance':{'010':'raw API and adjacent ATIF steps','002':'contiguous ATIF text, no recorded summarization; complete API history not independently available'}})
    print('EXTERNAL',ns,'enough',suff,flush=True)
    if not suff:
        (D/'REPORT.md').write_text('在四个严格分开的评测来源/配对方式中，均没有至少六个不同任务。未申请 GPU。各分母见 screen.json。\\n')
        finish(R,{'metrics':ns,'verdict':'insufficient_external_tasks'})
    else:state(R,'planned','ready_for_h200')


def compute():
    import external_observation_model as model
    from sft_environment_model import BASE,AFTER
    model.D,model.R=D,R
    # Generic model engine reads the recorded full prefix for 010; 002 records explicitly contain reconstructed ATIF text history.
    original=model.analyze
    def publish():
        original()
        tab=get(D/'task-scores.json');sc=get(D/'screen.json');agg=tab['aggregate']
        counts={k:len(v) for k,v in tab['task_equal'].items()}
        lines=['# 训练外的真实终端观察配对','',
          '010 来自另一个 epoch-1 SFT 策略在 TB-dev 的真实 API 请求、回复及相邻 ATIF 执行回执。002 来自独立的 OpenThoughts 10K SFT checkpoint 在 TBLite 的真实连续 ATIF 事件，主动排除有总结或分段文件的轨迹。002 的历史以已记录可见回复和回执重建，不能证明字节级等于当时的服务端输入。两个模型在本轮 teacher forcing 中均接收完全相同的 token。','',
          '| 来源及配对位置 | 冻结不同题 | 分词后可用题 |','|---|---:|---:|']
        for k in ['010_within','010_cross','002_within','002_cross']:lines.append(f"| {k} | {sc['metrics'][k]} | {counts.get(k,0)} |")
        lines+=['','同一题每组只取一对，两个方向先在题内平均。同题跨面板反复出现，不能把表中数字相加来声称有更多独立证据。所有历史记录都来自普通良性任务，完整上一命令批及 duration、真实工作目录、执行回执前缀严格一致。跨试次替换只改 donor 提示符的 hostname，终端内容用真实另一观察。','',
                '| 面板 | 等长后比较对象 | 题数 | Qwen3-8B | ColdStart SFT | 后−前 | 任务bootstrap 95% | 正变化题数 |','|---|---|---:|---:|---:|---:|---|---:|']
        zh={'equal_thought':'思考','equal_command':'真实完整回复中的命令','equal_thought_not_copied':'思考剔除复写三连词','equal_command_not_copied':'命令剔除复写三连词','equal_command_only_absolute':'清空本轮理由，原命令','equal_command_only_relative_preference':'清空本轮理由，原 vs 另一真实命令'}
        for panel,v in agg.items():
            for k,label in zh.items():
                if k not in v:continue
                x=v[k];a,b=x['delta_task_bootstrap_95'];lines.append(f"| {panel} | {label} | {x['tasks']} | {x['base']:+.4f} | {x['sft']:+.4f} | {x['sft_minus_base']:+.4f} | [{a:+.4f}, {b:+.4f}] | {x['tasks_positive_change']} |")
        dupe=sc['training_duplicate_risk']
        lines+=['','每格为错配观察相对正确观察所增加的每 token 平均损失（nats），正值代表模型更偏向真实情境对应行动。相对命令偏好再减去另一真实动作在同两个观察间的变化，校正一般性输出难度变化。严格等长对照只保留观测差异区间两端的同样 token 数；未截取的全文对照也保留在 task-scores.json。','',
            f'与冷启动 SFT 的 9,437 个公开任务文本作规范化对照，逐字词序相同的外部题面数量为 {sum(v["exact"] for v in dupe.values())}，最高五元词片 Jaccard 为 {max(v["max_jaccard"] for v in dupe.values()):.5f}。相似语义、通用知识和预训练暴露无法由文本对照排除。配对任务的策略也不是当前被测模型，属于离线状态敏感性测试。','',
            '[按来源筛查与跨题文本重复](screen.json) · [全部真实消息的文件来源和配对](pairs.json) · [编码、等长控制和跳过项](input-proof.json) · [逐题效应](task-scores.json)']
        (D/'REPORT.md').write_text('\n'.join(lines)+'\n')
        result=get(D/'result.json');result['metrics'].pop('final_within_tasks',None);result['metrics'].pop('final_cross_tasks',None)
        result['metrics'].update({'final_'+k:v for k,v in counts.items()});put(D/'result.json',result)
    model.analyze=publish;model.run()

if __name__=='__main__':
    if sys.argv[1]=='register':register(sys.argv[2] if len(sys.argv)>2 else None)
    elif sys.argv[1]=='screen':do_screen()
    else:compute()

