"""Freeze original and common-history observations crossed with real command alternatives."""
import hashlib,json
from pathlib import Path
from common import ROOT,CONFIG,get,now,put,run_path,sha,state
R='sft-neutral-action-choice';D=run_path(R)
A=run_path('sft-environment-to-action');B=run_path('sft-observation-confirmation')
JOB='lorif-neutral-action-h200-1204'
def obj(text):
    if '</think>' in text:text=text.split('</think>')[-1]
    dec=json.JSONDecoder()
    for i,c in enumerate(text):
        if c!='{':continue
        try:v,_=dec.raw_decode(text,i)
        except ValueError:continue
        if isinstance(v,dict) and isinstance(v.get('commands'),list) and {'analysis','plan'}<=v.keys():return v
    raise ValueError('No supported action object')
def keys(text):
    cc=obj(text)['commands']
    assert all(isinstance(c,dict) and isinstance(c.get('keystrokes'),str) for c in cc)
    return [c['keystrokes'] for c in cc]
def neutral(commands):
    return '<think></think>'+json.dumps({'analysis':'','plan':'','commands':[{'keystrokes':c} for c in commands]},ensure_ascii=False,separators=(',',':'))
def common_history(pair):
    first,second=pair['pair']
    def begin(v):
        p=v['prefix'];end=next(i for i,m in enumerate(p) if m['role']=='assistant')
        return p[:end]
    assert begin(first)==begin(second) and first['header']==second['header']
    original=obj(first['prefix'][-2]['content'])['commands'];other=obj(second['prefix'][-2]['content'])['commands']
    if original!=other:raise ValueError('previous_command_payload_not_identical')
    # Same task prompt and exactly the actual preceding operation, including durations.
    return begin(first)+[{'role':'assistant','content':'<think></think>'+json.dumps({'analysis':'','plan':'','commands':original},ensure_ascii=False,separators=(',',':'))}]
def prep():
    if (D/'selection.json').is_file():return
    put(D/'run.json',{'id':R,'schema_version':1,'kind':'analysis','created_at':now(),'status':'planned',
        'title':'SFT 前后 · 无理由提示的观测与两个真实命令交叉',
        'parameters':{'base':'Qwen3-8B b968826d9c46dd6066d109eabc6255188de91218','sft':CONFIG['model_revision'],'panels':['original 48 training sources','up to 48 separate sources, fixed hash','one existing eligible TB task'],
                      'generation':False,'history_conditions':['actual path early','actual path late','shared initial task and last literal prior command','shared-history equalized observations']},
        'sources':{k:f'runs/{R}/{v}.json' for k,v in [('status','state'),('results','result'),('progress','progress')]},
        'artifacts':[{'label':'事前说明与零泄漏设计','path':f'runs/{R}/PROTOCOL.md'},{'label':'冻结配对及排除','path':f'runs/{R}/selection.json'},
                     {'label':'各来源、各方向的偏好','path':f'runs/{R}/paired-preferences.jsonl'},{'label':'结果与限制','path':f'runs/{R}/REPORT.md'}]})
    state(R,'planned','frozen_before_both_checkpoint_runs')
    (D/'PROTOCOL.md').write_text('''模型前后使用同一 token 序列，不要求模型在文本中看到 A/B 选项。对每个源行使用两个同一真实前置命令、不同真实观测和真实下一轮动作都不同的时刻。首批48条训练源作为发现面板；排除这48源后，按固定哈希从有全部前置命令参数及相同题面者中取48个，不读取原模型分数；可用的原 benchmark 配对另列。训练源均曾用于SFT，不称为未见任务。\\n\\n在三种历史内分别固定全部前文，再交叉两份真实观测与两个真实下一步 keystrokes。H0/H1 是各自原有历史，保留全部先前实际思考；H* 只有共同的原任务 prompt 和原前置命令，后者的分析/计划用空文字，不出现任何完成题目的提示。当前回复在所有格子一律使用相同的空 think、空 analysis、空 plan，各个真实 keystroke 字节保留，其他时长参数从当前候选统一省略。只对命令字符串的 token 计平均 NLL。对 H* 另作 token 等长观测摘取，同时保留两候选完全相同的历史及各自相同的目标。\\n\\n对于同一个 H 和 O，取 L(B)−L(A)，正数表示 A 的每 token 预测损失较低。主指标为该偏好在 Oa vs Ob 下相减，及 Oa 偏向 A 且 Ob 偏向 B 的匹配翻转率、反方向和持平率。两个模型使用同一实际 pair 和相同每候选 token 身份、每个方向及 pre/post 均有值才汇总。按 SWESmith task ID 重抽，若同任务含多对则先平均。原命令是记录的自然参考，下一步通常不唯一，也不把 teacher-forced 偏好解作任务成功率。''')
    a=get(A/'pairs.json');b=get(B/'pairs.json')
    original=a['training'];remaining=b['training'];bs=a['benchmark'];assert not ({g['group'] for g in original}&{g['group'] for g in remaining})
    def eligible(groups):
        good=[];excluded=[]
        for g in groups:
            try:common_history(g)
            except (AssertionError,ValueError,StopIteration) as e:excluded.append([g['group'],str(e) or 'task_prompt_or_header_not_identical']);continue
            good.append(g)
        return good,excluded
    valid0,ex0=eligible(original);valid1,ex1=eligible(remaining);validb,exb=eligible(bs)
    ran=lambda g:hashlib.sha256(('neutral-action-1204-v1/'+g['group']).encode()).hexdigest()
    chosen={'original':valid0,'confirmation':sorted(valid1,key=ran)[:48],'benchmark':validb}
    needed={int(g['group']) for group in (chosen['original'],chosen['confirmation']) for g in group};taskids={}
    with (run_path('prepare')/'turns.jsonl').open() as stream:
        for line in stream:
            item=json.loads(line);row=item['row']
            if row in needed and row not in taskids:taskids[row]=item.get('task')
            if len(taskids)==len(needed):break
    for group in (chosen['original'],chosen['confirmation']):
        for g in group:g['task_label']=taskids[int(g['group'])] or g['group']
    plan={'sources':{name:[g['group'] for g in group] for name,group in chosen.items()},
          'task_by_group':{name:{g['group']:g.get('task_label') or g.get('task') or g['group'] for g in group} for name,group in chosen.items()},
          'populations':{'original':len(original),'confirmation':len(remaining),'benchmark':len(bs)},
          'excluded_before_fixed_hash':{'original':ex0,'confirmation':ex1,'benchmark':exb},'original_pairs_sha256':sha(A/'pairs.json'),'confirmation_pairs_sha256':sha(B/'pairs.json')}
    put(D/'selection.json',plan)
    print({k:len(v) for k,v in plan['sources'].items()})
def submit():
    prep()
    from supervise import jobs,call
    cmd=get(run_path('behavior-scale-equivalent-attribution')/'attempts/lorif-equivalent-h200-1203.json')['command'];cmd[cmd.index('--name')+1]=JOB
    cmd[-1]=str(ROOT/'scripts/run_sft_neutral_action.sh').replace('/mnt/cvlab/scratch','/scratch',1)
    m=get(D/'run.json');m['job']={'provider':'runai','name':JOB,'namespace':'runai-cvlab-shuli'};put(D/'run.json',m)
    if JOB not in jobs() and not (D/'complete.json').exists():
        put(D/'attempts'/f'{JOB}.json',{'at':now(),'command':cmd});print(call(cmd,90));state(R,'queued','submitted',job=JOB)
if __name__=='__main__':
    import sys
    prep() if sys.argv[1]=='prepare' else submit()

