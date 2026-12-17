"""Register before compute, wait for the primary B300 and run semantic validations."""
import fcntl
import subprocess
import time

from common import ROOT,get,now,put,run_path,state
from supervise import ENV,PROJECT,NS,archive,call,jobs

RUN='behavior-scale-semantic-b300'
D=run_path(RUN)
DEP='behavior-scale-b300'


def submit(job,brace_only=False):
    cfg=get(ROOT/'configs/trajectory-index.json')
    cmd=['runai','submit','-p',PROJECT,'--name',job,'--image',cfg['image'],'--image-pull-policy','IfNotPresent',
        '--node-pools','b300','--gpu','1','--cpu','8','--memory','48G','--large-shm','--backoff-limit','0',
        '--run-as-uid','223974','--run-as-gid','11166','--environment','USER=shuli','--environment','LOGNAME=shuli',
        '--existing-pvc','claimname=cvlab-scratch,path=/scratch','--command','--','/bin/bash',
        str(ROOT/'scripts/run_behavior_semantic_b300.sh').replace('/mnt/cvlab/scratch','/scratch',1)]
    if brace_only: cmd.append('--brace-only')
    put(D/'attempts'/f'{job}.json',{'at':now(),'command':cmd,'dependency':get(run_path(DEP)/'complete.json')})
    print(call(cmd,90),flush=True)
    state(RUN,'queued','semantic_b300_submitted',job=job)


def step():
    if not (run_path(DEP)/'complete.json').is_file():return False
    assert get(run_path(DEP)/'result.json')['metrics']['curvature_trajectories']==9437
    for f in ('exception','verification'):
        assert (run_path(f'behavior-scale-{f}-attribution')/'complete.json').is_file()
    info=get(D/'run.json');job=info['job']['name'];cluster=jobs()
    pods=cluster.get(job)
    if (D/'complete.json').is_file():
        if pods and all(p['status']['phase'] in ('Succeeded','Failed') for p in pods):
            archive(pods,RUN)
            release=call(['runai','delete','job',job,'-p',PROJECT],45)
            put(D/'release.json',{'at':now(),'job':job,'response':release})
            return True
        return job not in cluster
    if (D/'await-brace.json').exists() and not info['job'].get('brace_only'):
        # Old allocation must first release its GPU. A success marker from the
        # H200 alone never triggers a second simultaneous B300 GPU allocation.
        if pods and any(p['status']['phase'] not in ('Succeeded','Failed') for p in pods):
            return False
        if job in cluster and not (D/'two-stage-release.json').exists():
            if pods: archive(pods,RUN)
            out=call(['runai','delete','job',job,'-p',PROJECT],45)
            put(D/'two-stage-release.json',{'at':now(),'job':job,'output':out})
        h=run_path('behavior-scale-brace-attribution')
        if not all((h/k).exists() for k in ('complete.json','query-tokens.json','scope-plan.json')) or not (run_path('behavior-scale-brace-b300')/'selection.json').exists():
            return False
        info['job'].update(name='lorif-semantic-brace-1203',brace_only=True,attempt=0)
        put(D/'run.json',info)
        brace_path=run_path('behavior-scale-brace-b300')/'run.json'
        manifest=get(brace_path)
        if 'job' in manifest:
            manifest['job']['name']=info['job']['name']
            put(brace_path,manifest)
        return False
    if job not in cluster:
        if not (D/'attempts'/f'{job}.json').exists():
            submit(job,info['job'].get('brace_only',False))
            return False
        state(RUN,'failed','job_missing',job=job)
        return True
    if not pods:return False
    p=max(pods,key=lambda x:x['metadata']['creationTimestamp'])
    phase=p['status']['phase']
    if phase=='Pending':
        state(RUN,'starting' if p['spec'].get('nodeName') else 'queued','wait_for_b300',pod=p['metadata']['name'])
    if phase in ('Failed','Succeeded'):
        marker=D/'attempts'/f'{job}.terminal.json'
        seen=get(marker) if marker.exists() else {'at':time.time()}
        if not marker.exists():put(marker,seen)
        if time.time()-seen['at']<75:return False
        if (D/'complete.json').is_file():return False
        archive(pods,RUN)
        terms=[c.get('state',{}).get('terminated',{}) for c in p['status'].get('containerStatuses',[])]
        transient=(p['status'].get('reason') in ('Evicted','Preempted','Shutdown','NodeLost')
                   or any(t.get('exitCode') in (137,143) for t in terms)) and not any(t.get('reason')=='OOMKilled' for t in terms)
        attempt=info['job'].get('attempt',0)
        if transient and attempt<2:
            call(['runai','delete','job',job,'-p',PROJECT],45)
            base='lorif-semantic-brace-1203' if info['job'].get('brace_only') else 'lorif-semantic-b300-1203'
            info['job'].update(name=f'{base}-r{attempt+1}',attempt=attempt+1)
            put(D/'run.json',info);state(RUN,'restarting','recover_after_preemption')
            return False
        if get(D/'state.json')['state']!='failed':
            state(RUN,'failed','terminal_without_outputs',job=job,terminal=phase)
        return True
    return False


if __name__=='__main__':
    with (D/'supervisor.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while True:
            try:
                done=step()
                put(D/'supervisor.json',{'at':now(),'active':not done})
                if done:break
            except Exception as e:
                put(D/'supervisor.json',{'at':now(),'active':True,'error':str(e)})
                print(str(e),flush=True)
            time.sleep(20)
