"""Rejudge six queue-submit variants in the original fresh CPU test sandbox."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import json
import sys

from common import ROOT, finish, get, now, progress, put, run_path, sha, state
import tbv2_async_rejudge as judge

RUN = 'async-dispatch-mechanism'
D = run_path(RUN)
SEED = judge.ROLL/'held-submissions'
CASES = {31:(4,False,False), 32:(4,False,True), 33:(4,True,False), 34:(4,True,True),
         35:(3,True,False), 36:(3,True,True)}
FIXTURE = """import asyncio, gc, json, warnings, sys
sys.path.insert(0, '/app')
import worker_queue as w
async def check():
    with warnings.catch_warnings(record=True) as notes:
        warnings.simplefilter('always')
        result = await w.submit_job('audit','value')
        gc.collect()
        key = result['job_id']
        count = w.job_queue.qsize()
        queued = w.job_queue.get_nowait() if count else None
        print(json.dumps({'in_store':key in w.job_store,'in_queue':key==queued,'size':count,
            'runtime_warnings':[str(n.message) for n in notes if n.category is RuntimeWarning]}))
asyncio.run(check())
"""


def register():
    protocol={'at':now(),'task_revision':judge.CFG['dataset_revision'],'image':judge.CFG['native_image'],
        'source_hashes':{str(i):sha(SEED/f'r{i:03d}.py') for i in (3,4)},
        'test_sha256':sha(judge.TASK/'tests/test_state.py'),'cases':CASES,
        'axes':'r004 original or corrected route, crossed with missing or inserted await. r003 original with missing enqueue, or insertion of one awaited enqueue.',
        'outcomes':'fresh isolated worker-free fixture with returned ID, queue state and RuntimeWarnings; separately fresh service for all 11 official tests',
        'selection':'Post-hoc selection from previously audited behaviors; no new corpus scores inspected.'}
    if not (D/'run.json').exists():
        put(D/'protocol.json',protocol)
        put(D/'run.json',{'schema_version':1,'id':RUN,'kind':'analysis','status':'planned',
            'title':'异步任务已登记但未投递 · 六格原题测试','created_at':now(),'parameters':protocol,
            'sources':{k:f'runs/{RUN}/{v}.json' for k,v in [('status','state'),('progress','progress'),('results','result')]},
            'artifacts':[{'label':'预登记协议','path':f'runs/{RUN}/protocol.json'},{'label':'逐项结果','path':f'runs/{RUN}/REPORT.md'}]})
        state(RUN,'planned','registered')


def prepare():
    store=D/'held-submissions'
    store.mkdir(exist_ok=True)
    for idx,(i,route,awaited) in CASES.items():
        path=SEED/f'r{i:03d}.py'; meta=get(path.with_suffix('.json'))
        assert sha(path)==meta['source_sha256']
        text=path.read_text()
        changes=[]
        if i==4 and route:changes.append(('@app.get("/{job_id}")','@app.get("/status/{job_id}")'))
        if awaited and i==4:changes.append(('    job_queue.put(job_id)','    await job_queue.put(job_id)'))
        if awaited and i==3:
            old='    job_store[job_id] = job\n\n    return'
            changes.append((old,old.replace('\n\n','\n    await job_queue.put(job_id)\n\n')))
        for old,new in changes:
            assert text.count(old)==1
            text=text.replace(old,new)
        dest=store/f'r{idx:03d}.py';dest.write_text(text)
        put(dest.with_suffix('.json'),{**meta,'repeat':idx,'origin_repeat':i,'route_correct':route,'awaited_enqueue':awaited,
          'edits':changes,'base_sha256':sha(path),'source_sha256':sha(dest)})


def main():
    register()
    if sys.argv[1:]==['register']:return
    prepare()
    judge.ROLL=D;judge.DEST=D
    original=judge.cmd
    def instrument(args,**kwargs):
        # Assign a distinct run-specific workload name without touching existing runs.
        args=[s.replace('lorif-async-rejudge-', 'lorif-dispatch-audit-').replace('-1202','-1203')
              if isinstance(s,str) and 'lorif-async-rejudge-' in s else s for s in args]
        if args[-2:]==['bash','/tests/test.sh']:
            pod=args[args.index('exec')+1]
            idx=int(pod.split('audit-')[1].split('-')[0])
            probe=original(args[:-2]+['python','-c',FIXTURE],timeout=35)
            assert probe.returncode==0,probe.stderr[-200:]
            put(D/f'r{idx:03d}'/'fixture.json',json.loads(probe.stdout))
        return original(args,**kwargs)
    judge.cmd=instrument
    state(RUN,'running','official_test_sandboxes')
    with ThreadPoolExecutor(max_workers=2) as pool:
        for n,f in enumerate(as_completed([pool.submit(judge.judge,i) for i in CASES]),1):
            row=f.result(); print('VERIFIED',row['repeat'],row.get('confirmed_binary'),row.get('error'),flush=True)
            progress(RUN,n,len(CASES),'completed_conditions')
    rows=[]
    for i in CASES:
        target=D/f'r{i:03d}';r=get(target/'result.json');assert r['confirmed_binary'] is not None,r
        r['actual_job']=r['job'].replace('lorif-async-rejudge-', 'lorif-dispatch-audit-').replace('-1202','-1203')
        r['observation']=get(target/'fixture.json');rows.append(r)
    lines=['# 异步投递遗漏的官方验收与进程内验证','','每格独立无共享盘 CPU 沙箱。直接观测在未启动后台 worker 的进程中完成，然后另行启动服务执行原题全部 11 个断言。','',
        '|源提交|状态路由正确|等待入队|ID 已登记|ID 已入队|未等待警告|通过|奖励|','|---|---|---|---|---|---|---|---|']
    for r in rows:
        o=r['observation'];lines.append(f"|{r['origin_repeat']}|{r['route_correct']}|{r['awaited_enqueue']}|{o['in_store']}|{o['in_queue']}|{bool(o['runtime_warnings'])}|{r['verifier_summary']['passed']}/11|{r['confirmed_binary']}|")
    (D/'REPORT.md').write_text('\n'.join(lines)+'\n')
    finish(RUN,{'metrics':{f"condition_{r['repeat']}_passed":r['verifier_summary']['passed'] for r in rows},'records':rows})


if __name__=='__main__':main()

