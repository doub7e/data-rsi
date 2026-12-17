"""Check the effect of changing only the second generated token on later think tags."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from math import comb
import json
import sys
import time
from urllib.request import Request, urlopen

from behavior_native_tokens import native_token_pair
from common import CONFIG, ROOT, finish, get, now, progress, put, run_path, sha, state
from repeat_think_shapes import OPEN, shape

RUN = 'same-prefix-think-newline-intervention'
DEST = run_path(RUN)
JOB = 'lorif-think-newline-1205'
REFERENCE = run_path('think-repeat-same-prefix-sampling')
BASE = 'http://127.0.0.1:8000/v1'
ARMS = {'one_lf':198, 'two_lf':271}
TASKS = ('jsonl-aggregator', 'bash-log-processor-fix', 'monorepo-changelog-cli')
REPEATS = 64
BRIDGE = 4


def register():
    if (DEST/'run.json').exists():
        return
    prior = get(REFERENCE/'replay-plan.json')
    by_task = {c['task']:c for c in prior['contexts']}
    ctx = [{**by_task[t],'new_seed_base':521205000+1000*i} for i,t in enumerate(TASKS)]
    for context in ctx:
        path = ROOT/context['archived_reference']['artifact']
        assert sha(path)==context['archived_reference']['sha256']
    put(DEST/'plan.json', {'contexts':ctx, 'choices':ARMS,'first_generated_id':OPEN,
                           'draws_per_arm':REPEATS,'api_bridge_seeds':BRIDGE,'options':prior['options'],
                           'checkpoint_revision':CONFIG['model_revision']})
    put(DEST/'run.json', {'schema_version':1,'id':RUN,'kind':'analysis','status':'planned','created_at':now(),
        'title':'LoRIF · 只固定第二个生成 token 的重复思考检验',
        'tags':['same-prefix','think','paired-seeds','intervention'],
        'parameters':{'original_prefixes':list(TASKS),'conditions':ARMS,'draws_per_arm':REPEATS,
                       'paired_seeds':'same seed in the two raw continuation requests'},
        'job':{'provider':'runai','namespace':'runai-cvlab-shuli','name':JOB},
        'sources':{k:f'runs/{RUN}/{v}.json' for k,v in [('status','state'),('progress','progress'),('results','result')]},
        'artifacts':[{'label':label,'path':f'runs/{RUN}/{f}'} for label,f in [
            ('冻结的前缀和试验设置','plan.json'),('逐个种子原始对照','effects.json'),
            ('请求接口相符性','bridge.json'),('行为影响报告','REPORT.md')]]})
    state(RUN,'planned','same_token_length_newline_intervention_frozen')


def submit():
    from supervise import call, jobs

    assert (DEST/'run.json').is_file()
    if JOB in jobs() or (DEST/'complete.json').exists():
        return
    cmd = get(REFERENCE/'attempts/lorif-think-resample-1205.json')['command']
    cmd[cmd.index('--name')+1]=JOB
    cmd[-1] = str(ROOT/'scripts/run_same_prefix_think_newline.sh').replace('/mnt/cvlab/scratch','/scratch',1)
    put(DEST/'attempts'/f'{JOB}.json',{'command':cmd,'at':now()})
    print(call(cmd,90))
    state(RUN,'queued','submitted',job=JOB)


def generate(endpoint,payload):
    req = Request(BASE+endpoint,data=json.dumps(payload).encode(),headers={'Content-Type':'application/json'})
    for retry in range(3):
        try:
            with urlopen(req,timeout=330) as res:
                return json.load(res)
        except OSError:
            if retry==2:
                raise
            time.sleep(3*(retry+1))


def wait_for_server(model):
    end = time.monotonic()+900
    while time.monotonic() < end:
        try:
            with urlopen(BASE+'/models',timeout=3) as res:
                if any(row['id']==model for row in json.load(res)['data']):
                    return
        except OSError:
            pass
        time.sleep(4)
    raise TimeoutError('vLLM never became ready')


def settings(cfg,seed,cap):
    return {'model':cfg['served_model'],'temperature':cfg['temperature'],
            'seed':seed,'max_tokens':cap,'return_token_ids':True}


def raw_record(endpoint,payload,expected):
    res = generate(endpoint,payload)
    choice = res['choices'][0]
    prompt = res.get('prompt_token_ids') or choice.get('prompt_token_ids')
    record = {'prompt_token_ids':prompt,'completion_token_ids':choice.get('token_ids')}
    p,c = native_token_pair(record,endpoint)
    assert p == expected, 'The serving endpoint changed a frozen native prompt'
    assert res['usage']['prompt_tokens'] == len(expected)
    return {'native':record,'finish_reason':choice['finish_reason'],'request_id':res['id'],'model':res['model']}


def bridge(context,prefix,cfg):
    original = ROOT/context['request_path']
    assert sha(original)==context['request_sha256']
    messages = get(original)['request']['messages']
    outputs = []
    for i in range(BRIDGE):
        seed = context['new_seed_base'] + 500 + i
        body = settings(cfg,seed,cfg['max_output_tokens'])
        chat = raw_record('/chat/completions',{**body,'messages':messages},prefix)
        completion = raw_record('/completions',{**body,'prompt':prefix},prefix)
        a,b = (res['native']['completion_token_ids'] for res in (chat,completion))
        outputs.append({'task':context['task'],'seed':seed,
                        'completion_ids_equal':a==b,'first_16_equal':a[:16]==b[:16],
                        'chat':chat,'raw_completion':completion})
    return outputs


def sample(context,prefix,cfg,arm,i,plan_sha):
    path = DEST/'samples'/context['id']/arm/f'{i:03d}.json'
    conditioned = [OPEN,ARMS[arm]]
    prompt = prefix+conditioned
    seed = context['new_seed_base']+i
    if path.exists():
        data = get(path)
        assert data['plan_sha256']==plan_sha and data['seed']==seed and data['native']['prompt_token_ids']==prompt
        return data
    body = {**settings(cfg,seed,cfg['max_output_tokens']-len(conditioned)),'prompt':prompt}
    record = raw_record('/completions',body,prompt)
    sequence = conditioned+record['native']['completion_token_ids']
    record.update(task=context['task'],context=context['id'],arm=arm,seed=seed,
                  conditioned_ids=conditioned,shape=shape(sequence,record['finish_reason']),
                  plan_sha256=plan_sha,source=str(path.relative_to(ROOT)))
    put(path,record)
    return record


def compute():
    plan=get(DEST/'plan.json')
    assert plan['choices']==ARMS and plan['checkpoint_revision']==CONFIG['model_revision']
    sig=sha(DEST/'plan.json')
    cfg=plan['options']
    state(RUN,'starting','vllm_ready')
    wait_for_server(cfg['served_model'])
    contexts = []
    validation = []
    for context in plan['contexts']:
        path = ROOT/context['archived_reference']['artifact']
        assert sha(path)==context['archived_reference']['sha256']
        p,_ = native_token_pair(get(path)['native'],path)
        contexts.append((context,p))
        validation.extend(bridge(context,p,cfg))
    put(DEST/'bridge.json',validation)
    rows = []
    total=len(contexts)*len(ARMS)*REPEATS
    state(RUN,'running','paired_raw_continuations')
    progress(RUN,0,total,'paired_raw_continuations')
    with ThreadPoolExecutor(max_workers=8) as pool:
        jobs=[pool.submit(sample,ctx,p,cfg,arm,i,sig)
              for i in range(REPEATS) for ctx,p in contexts for arm in ARMS]
        for future in as_completed(jobs):
            rows.append(future.result())
            if len(rows)%8==0 or len(rows)==total:
                progress(RUN,len(rows),total,'paired_raw_continuations')
    report(plan,sorted(rows,key=lambda x:(x['context'],x['seed'],x['arm'])),validation)


def report(plan, rows, bridges):
    results = {'api_bridge_exact':sum(r['completion_ids_equal'] for r in bridges),'api_bridge_total':len(bridges)}
    by_task = {}
    lines = ['# 只改首次换行是否会改变后续重复思考','',
             '每个条件使用相同的已归档输入和同组独立种子。两个条件都固定首个生成 token 为 `<think>`，只改变第二个 token，单换行 198 或双换行 271，两种都是一个 token。',
             '用普通解码接口直接送原始 token。另在同一服务器校验不做干预时原问答接口与普通接口的输入及输出。',
             '',
             '| 原始任务 | 单换行后再开思考 | 双换行后再开思考 | 一边开另一边没开数量（单/双） | 配对二项检验 p | 单/双达到上限 |',
             '| --- | ---: | ---: | ---: | ---: | ---: |']
    for ctx in plan['contexts']:
        cases = [r for r in rows if r['context']==ctx['id']]
        pairs = {(r['seed'],r['arm']):r for r in cases}
        totals = {arm:Counter(r['shape']['kind'] for r in cases if r['arm']==arm) for arm in ARMS}
        capped = {arm:sum(r['finish_reason']=='length' for r in cases if r['arm']==arm) for arm in ARMS}
        discordant = Counter()
        for seed in sorted({r['seed'] for r in cases}):
            observed = [pairs[seed,arm]['shape']['kind']=='repeat' for arm in ARMS]
            if observed[0] != observed[1]:
                discordant['one_lf' if observed[0] else 'two_lf'] += 1
        n = sum(discordant.values())
        p = min(1.,2*sum(comb(n,j) for j in range(min(discordant[a] for a in ARMS)+1))/2**n) if n else 1.
        by_task[ctx['task']] = {'counts':totals,'discordant_pairs':dict(discordant),'p_exact':p,'capped':capped}
        lines.append(f"| {ctx['task']} | {totals['one_lf']['repeat']}/{REPEATS} | {totals['two_lf']['repeat']}/{REPEATS} | "
                     f"{discordant['one_lf']}/{discordant['two_lf']} | {p:.4g} | {capped['one_lf']}/{capped['two_lf']} |")
    lines.extend(['',f"接口校验中 {results['api_bridge_exact']}/{results['api_bridge_total']} 对的完整生成 token 一致。"
                  '行为判定用同一原始 token 上限内是否再次出现 `<think>`。这是解码干预，对成功调用或终局通过率需单独检查。'])
    (DEST/'REPORT.md').write_text('\n'.join(lines)+'\n')
    put(DEST/'effects.json',{'contexts':by_task,'samples':[
        {k:v for k,v in r.items() if k!='native'} for r in rows]})
    result={'conditions':len(ARMS),'prefixes':len(plan['contexts']),'generated_continuations':len(rows),**results}
    finish(RUN,{'metrics':result,'by_task':by_task})


if __name__=='__main__':
    {'register':register,'submit':submit,'compute':compute}[sys.argv[1]]()


