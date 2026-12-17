"""Submit registered stages and keep H200 jobs queued. Reconcile only this experiment's jobs."""
import fcntl
import json
import os
from urllib.request import urlopen
import subprocess
import time

from common import ROOT, CONFIG as cfg, finish, get, now, progress, put, run_path, state

NS='runai-cvlab-shuli'
PROJECT='cvlab-shuli'
ENV={**os.environ,'KUBECONFIG':str(ROOT.parent.parent/'.codex/secrets/native-runai-kubeconfig.json')}
LOCK=ROOT/'runs/supervisor.lock'
WORKERS=[f'index-{i}' for i in range(cfg['full_workers'])]
STAGES=['assets','prepare','pilot',*WORKERS]
CHECKS=ROOT/'runs/index/supervisor.json'


def call(args,timeout=30):
    p=subprocess.run(args,env=ENV,capture_output=True,text=True,timeout=timeout)
    if p.returncode:
        raise RuntimeError((p.stderr or p.stdout)[-1600:])
    return p.stdout


def jobs():
    pods=json.loads(call(['kubectl','get','pods','-n',NS,'-o','json']))['items']
    all_jobs=json.loads(call(['kubectl','get','runaijobs','-n',NS,'-o','json']))['items']
    by_job={j['metadata']['name']:[] for j in all_jobs}
    for p in pods:
        name=p['metadata']['labels'].get('workloadName')
        if name in by_job:
            by_job[name].append(p)
    return by_job


def register(worker):
    run=run_path(worker)
    if (run/'run.json').exists():
        return
    put(run/'run.json',{'schema_version':1,'id':worker,'title':f'LoRIF Audit · H200 索引分片 {worker}',
        'kind':'analysis','status':'planned','created_at':now(),
        'sources':{'status':f'runs/{worker}/state.json','progress':f'runs/{worker}/progress.json',
                   'results':f'runs/{worker}/result.json'},
        'artifacts':[{'label':'索引配置','path':'configs/index.json'}]})
    state(worker,'planned','waiting_for_pilot')


def submit(stage,name):
    gpu=stage not in ('assets','prepare')
    cpus=8 if gpu else 4
    memory='48G' if gpu else '24G'
    entry=str(ROOT/'scripts/run.sh').replace('/mnt/cvlab/scratch','/scratch',1)
    cmd=['runai','submit','-p',PROJECT,'--name',name,'--image',cfg['image'],
         '--gpu',str(int(gpu)),'--cpu',str(cpus),'--memory',memory,'--backoff-limit','0',
         '--run-as-uid','223974','--run-as-gid','11166','--environment','USER=shuli','--environment',
         'LOGNAME=shuli','--existing-pvc','claimname=cvlab-scratch,path=/scratch']
    if gpu:
        cmd+=['--node-pools','h200']
    cmd+=['--command','--','/bin/bash',entry,stage]
    if stage in WORKERS:
        cmd+=['--partition',str(WORKERS.index(stage)),'--workers',str(len(WORKERS))]
    intent=run_path(stage)/'attempts'/f'{name}.json'
    put(intent,{'submitted_at':now(),'command':cmd})
    print('SUBMIT',stage,name,flush=True)
    print(call(cmd,90),flush=True)


def archive(pods,stage):
    for p in pods:
        name=p['metadata']['name']
        out=run_path(stage)/'attempts'/f'{name}.cluster.log'
        try:
            out.write_text(call(['kubectl','logs','-n',NS,name,'--tail=150'],15))
        except Exception as e:
            out.write_text(str(e))
        statuses=p['status'].get('containerStatuses',[])
        put(out.with_suffix('.json'),{'pod':name,'phase':p['status'].get('phase'),
            'reason':p['status'].get('reason'),'container_statuses':statuses,'at':now()})


def progress_parent():
    fdir=run_path('index')/'factors'
    rows=[get(p) for p in fdir.glob('shard-*.json')]
    committed=sum(r['end']-r['start'] for r in rows)
    total=get(run_path('prepare')/'result.json')['metrics']['turns']
    note = {'shards':len(rows)}
    if rows:
        note['prefix_tokens_committed'] = sum(r['prefix_tokens'] for r in rows)
        note['shard_seconds_total'] = sum(r['seconds'] for r in rows)
    progress('index',committed,total,'committed_shards',**note)
    return rows, total


def finalize():
    records,total=progress_parent()
    records.sort(key=lambda r:r['index'])
    fdir=run_path('index')/'factors'
    contract=get(run_path('pilot')/'result.json')['projection']
    rank=get(run_path('pilot')/'result.json')['metrics']['storage_rank']
    assert all(get(run_path(w)/'result.json')['contract']==contract for w in WORKERS)
    assert sum(x['end']-x['start'] for x in records)==total
    position=0
    for i,r in enumerate(records):
        name=f'shard-{i:06d}.safetensors'
        assert r['index']==i and r['start']==position and r['end']>position and r['rank']==rank
        assert (fdir/name).stat().st_size==r['bytes']
        r['file']=name
        position=r['end']
    assert position==total
    layers=[{**s,'key':f'L{i:03d}','factor_rank':rank} for i,s in enumerate(contract['layers'])]
    put(fdir/'manifest.json',{'format':'lorif-bundled-factors-v1','num_examples':total,
        'storage_dtype':cfg['storage_dtype'],'layers':layers,'shards':records,
        'metadata':contract,'turns_ledger':'../../prepare/turns.jsonl'})
    p=run_path('index')/'run.json'
    m=get(p)
    artifacts=[
        {'label':'索引 manifest','path':'runs/index/factors/manifest.json'},
        {'label':'索引顺序与 turn 来源','path':'runs/prepare/turns.jsonl'},
        {'label':'按 turn 数据统计','path':'runs/prepare/result.json'},
        {'label':'投影与压缩数值预检','path':'runs/pilot/result.json'},
    ]
    m['artifacts']=(m.get('artifacts') or [])+artifacts
    put(p,m)
    finish('index',{'metrics':{'indexed_turns':total,'shards':len(records),'modules':len(layers),
                               'storage_rank':rank,'factor_GiB':sum(x['bytes'] for x in records)/2**30},
                    'manifest':'runs/index/factors/manifest.json','turn_ledger':'runs/prepare/turns.jsonl'})



def verify_board():
    url = f'http://127.0.0.1:18765/api/experiments/{ROOT.name}/runs/'
    expected = get(run_path('index')/'result.json')['metrics']
    with urlopen(url+'index', timeout=12) as response:
        board = json.load(response)
    results = board.get('results') or {}
    if board['live']['state'] != 'succeeded' or not all(results.get(k)==v for k,v in expected.items()):
        raise RuntimeError('Waiting for finalized index status and metrics to appear on board')
    with urlopen(url+'prepare/training-sample/0', timeout=12) as response:
        sample = json.load(response)
    if not sample.get('items'):
        raise RuntimeError('Board dialogue preview missing')
    put(run_path('index')/'board-verification.json', {'at':now(),'verified':True,
        'state':board['live']['state'],'indexed_turns':expected['indexed_turns'],
        'prepared_dialogue_preview_readable':True})

def step():
    cluster=jobs()
    if (run_path('index')/'complete.json').exists():
        verify_board()
        return True
    for stage in STAGES:
        run=run_path(stage)
        m=get(run/'run.json')
        job=m.get('job',{}).get('name')
        if (run/'complete.json').exists():
            if stage=='prepare' and m['sources'].get('training_data') is None:
                m['sources']['training_data']='runs/prepare/data/train.jsonl'
                m['artifacts'] += [{'label':'turn 数据普查','path':'runs/prepare/result.json'}]
                put(run/'run.json',m)
            if job in cluster and cluster[job] and all(p['status']['phase'] in ('Succeeded','Failed') for p in cluster[job]):
                archive(cluster[job],stage)
                call(['runai','delete','job',job,'-p',PROJECT],45)
                del cluster[job]
            continue
        base='lorif-audit-'+stage+'-'+cfg['pipeline_id']
        if job is None:
            job=base
            m['job']={'provider':'runai','namespace':NS,'name':job}
            put(run/'run.json',m)
        if job not in cluster:
            state(stage,'queued','submitting_H200' if stage not in ('assets','prepare') else 'submitting_cpu')
            submit(stage,job)
        elif cluster[job]:
            pods=cluster[job]
            latest=max(pods,key=lambda p:(p['metadata']['creationTimestamp'],p['metadata']['name']))
            phase=latest['status']['phase']
            if phase in ('Succeeded','Failed'):
                archive(pods,stage)
                current=get(run/'state.json')
                terminal=latest['status']
                reason=terminal.get('reason','')
                terms=[c.get('state',{}).get('terminated',{}) for c in terminal.get('containerStatuses',[])]
                text=current.get('error','')
                transient=(reason in ('Evicted','Preempted','NodeLost','Shutdown')
                           or any(t.get('exitCode') in (137,143) and t.get('reason')!='OOMKilled' for t in terms)
                           or (stage=='assets' and any(x in text.lower() for x in ('timeout','connect','remoteprotocol','429','503'))))
                prior=job.rsplit('-r',1)
                attempt=int(prior[-1]) if len(prior)==2 and prior[-1].isdigit() else 0
                if transient and attempt<2:
                    next_job=base+f'-r{attempt+1}'
                    call(['runai','delete','job',job,'-p',PROJECT],45)
                    m['job']['name']=next_job
                    put(run/'run.json',m)
                    state(stage,'restarting','bounded_retry',previous_job=job,reason=reason or 'transient_exit')
                    submit(stage,next_job)
                else:
                    state(stage,'failed','terminal_without_complete',error=text or f'{phase}: {reason or terms}')
                    state('index','failed','upstream_stage_failed',stage_name=stage,error=text or str(terms))
                    return True
            elif phase=='Pending' and not (run/'progress.json').exists():
                state(stage,'queued','waiting_for_pod',pod=latest['metadata']['name'])
        if stage not in WORKERS:
            return False
    if all((run_path(w)/'complete.json').exists() for w in WORKERS):
        finalize()
        verify_board()
        return True
    return False


def main():
    with LOCK.open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for worker in WORKERS:
            register(worker)
        while True:
            try:
                done=step()
                put(CHECKS,{'at':now(),'controller':'stopped' if done else 'monitoring'})
                if done:
                    return
                if (run_path('prepare')/'complete.json').exists():
                    if (run_path('pilot')/'complete.json').exists():
                        state('index','running','full_index')
                    progress_parent()
                else:
                    state('index','planned','waiting_for_inputs')
            except Exception as e:
                put(CHECKS,{'at':now(),'controller':'retrying_reconciliation','error':f'{type(e).__name__}: {e}'})
                print('RECONCILE ERROR',str(e),flush=True)
            time.sleep(25)


if __name__=='__main__':
    main()
