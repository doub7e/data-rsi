"""Resume preempted main audit workers and run full-trajectory validation."""
import fcntl
import json
import time
from common import ROOT,get,put,now,run_path,state
from supervise import NS,PROJECT,archive,call,jobs
H='behavior-scale-format-attribution'
B='behavior-scale-b300'
S='behavior-scale-sampling'
REVIEW='behavior-scale-retrieval'
OUT=run_path('behavior-scale-comparison')


def select_aggregates():
    h=run_path(H);b=run_path(B)
    if (b/'selection.json').exists():return
    groups=get(h/'scope-plan.json')['aggregates']
    selected=[]
    for g in groups:
        family,subset=g['source_contrast'].split('__',1)
        scope=g['scope']
        if subset=='mean':
            selected.append(g['id'])
        elif subset in ('seed_even','seed_odd','task_half_a','task_half_b') and (
            scope=='full' or scope==('action' if family=='python_heredoc' else 'local')):
            selected.append(g['id'])
    assert selected
    put(b/'selection.json',{'source_run':H,'aggregate_ids':selected,
        'rule':'Predetermined before B300 results: all covered family means in all five scopes; one seed/task split in full and behavior-local scope where available.'})


def b300_cmd(name):
    image=get(ROOT/'configs/trajectory-index.json')['image']
    return ['runai','submit','-p',PROJECT,'--name',name,'--image',image,'--image-pull-policy','IfNotPresent',
            '--node-pools','b300','--gpu','1','--cpu','8','--memory','64G','--large-shm','--backoff-limit','0',
            '--existing-pvc','claimname=cvlab-scratch,path=/scratch','--run-as-uid','223974','--run-as-gid','11166',
            '--environment','USER=shuli','--environment','LOGNAME=shuli','--command','--','/bin/bash',
            str(ROOT/'scripts/run_behavior_scale_b300.sh').replace('/mnt/cvlab/scratch','/scratch',1)]


def cleanup(run,name,pods):
    dest=run_path(run)/'attempts'/f'{name}.released.json'
    if not dest.exists():
        archive(pods,run)
        put(dest,{'at':now(),'response':call(['runai','delete','job',name,'-p',PROJECT],45)})


def reconcile(run,cluster,allowed):
    d=run_path(run);info=get(d/'run.json');name=info['job']['name']
    pods=cluster.get(name)
    if (d/'complete.json').exists():
        if pods and all(p['status']['phase'] in ('Succeeded','Failed') for p in pods):
            cleanup(run,name,pods)
        return 'done'
    if not allowed:return 'waiting'
    if name not in cluster:
        if run==B:
            select_aggregates()
            cmd=b300_cmd(name)
        else:
            intent=d/'attempts'/f'{name}.json'
            if not intent.exists():return 'waiting'
            cmd=get(intent)['command']
        put(d/'attempts'/f'{name}.json',{'at':now(),'command':cmd})
        print(call(cmd,90),flush=True)
        state(run,'queued','runai_submitted')
        return 'queued'
    if not pods:return 'queued'
    p=max(pods,key=lambda p:p['metadata']['creationTimestamp'])
    phase=p['status']['phase']
    if phase not in ('Failed','Succeeded'):return phase
    marker=d/'attempts'/f'{name}.terminal.json'
    observed=get(marker) if marker.exists() else {'timestamp':time.time()}
    put(marker,observed)
    if time.time()-observed['timestamp']<90:return 'finishing'
    statuses=[s.get('state',{}).get('terminated',{}) for s in p['status'].get('containerStatuses',[])]
    transient=(p['status'].get('reason') in ('Evicted','Preempted','Shutdown','NodeLost') or
               any(t.get('exitCode') in (137,143) for t in statuses))
    transient=transient and all(t.get('reason')!='OOMKilled' for t in statuses)
    attempts=info['job'].get('restarts',0)
    if transient and attempts<2:
        cmd=get(d/'attempts'/f'{name}.json')['command']
        retry=name.split('-retry')[0]+f'-retry{attempts+1}'
        cmd[cmd.index('--name')+1]=retry
        archive(pods,run)
        call(['runai','delete','job',name,'-p',PROJECT],45)
        put(d/'attempts'/f'{retry}.json',{'at':now(),'command':cmd})
        info['job'].update(name=retry,restarts=attempts+1)
        put(d/'run.json',info)
        state(run,'restarting','preemption_recovery')
        return 'retrying'
    return 'failed'


def step():
    cluster=jobs()
    for run in (S,):
        reconcile(run,cluster,False)
    h=reconcile(H,cluster,True)
    review_done=(run_path(REVIEW)/'complete.json').exists()
    b=reconcile(B,cluster,h=='done' and review_done)
    put(OUT/'supervisor.json',{'at':now(),'h200':h,'h200_review_done':review_done,'b300':b})
    return b=='done' or h=='failed' or b=='failed'


if __name__=='__main__':
    with (OUT/'supervisor.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while True:
            try:
                if step():break
            except Exception as e:
                print(type(e).__name__,str(e),flush=True)
                put(OUT/'supervisor.json',{'at':now(),'error':str(e)})
            time.sleep(20)
