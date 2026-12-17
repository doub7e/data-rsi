"""Start the full B300 comparison after both H200 computations commit."""
import fcntl
import time

from common import ROOT,get,now,put,run_path,state
from supervise import NS,PROJECT,archive,call,jobs

RUN='tbv2-completion-b300-attribution'
DEST=run_path(RUN)
DEPENDENCIES=('tbv2-completion-mean-attribution','tbv2-completion-attribution')
CONFIG=get(ROOT/'configs/trajectory-index.json')


def completed(run):
    return (run_path(run)/'complete.json').is_file()


def submit(name):
    path=str(ROOT/'scripts/run_completion_b300_attribution.sh').replace('/mnt/cvlab/scratch','/scratch',1)
    cmd=['runai','submit','-p',PROJECT,'--name',name,'--image',CONFIG['image'],
         '--node-pools','b300','--image-pull-policy','IfNotPresent','--gpu','1','--cpu','8','--memory','48G','--large-shm',
         '--backoff-limit','0','--existing-pvc','claimname=cvlab-scratch,path=/scratch',
         '--run-as-uid','223974','--run-as-gid','11166','--environment','USER=shuli',
         '--environment','LOGNAME=shuli','--command','--','/bin/bash',path]
    put(DEST/'attempts'/f'{name}.json',{'at':now(),'command':cmd})
    print(call(cmd,90),flush=True)
    state(RUN,'queued','waiting_for_b300',job=name)


def release_completed(cluster,run):
    path=run_path(run)
    name=get(path/'run.json')['job']['name']
    pods=cluster.get(name)
    if not completed(run) or not pods or not all(
        x['status']['phase'] in ('Succeeded','Failed') for x in pods
    ):
        return
    report=path/'attempts'/f'{name}.released.json'
    if not report.exists():
        archive(pods,run)
        output=call(['runai','delete','job',name,'-p',PROJECT],45)
        put(report,{'at':now(),'job':name,'response':output})


def step():
    cluster=jobs()
    for run in DEPENDENCIES:
        release_completed(cluster,run)
    name=get(DEST/'run.json')['job']['name']
    pods=cluster.get(name)
    if completed(RUN):
        release_completed(cluster,RUN)
        return True
    if not all(completed(run) for run in DEPENDENCIES):
        return False
    assert completed('trajectory-index') and (run_path('trajectory-index')/'factors/manifest.json').exists()
    if name not in cluster:
        submit(name)
    elif pods and all(x['status']['phase'] in ('Succeeded','Failed') for x in pods):
        marker=DEST/'terminal-observations.json'
        observations=get(marker)['count']+1 if marker.exists() else 1
        put(marker,{'at':now(),'count':observations})
        if observations>=3 and not completed(RUN):
            archive(pods,RUN)
            previous=get(DEST/'state.json')
            state(RUN,'failed','exited_without_result',error=previous.get('error'),
                  pod_states=[x['status']['phase'] for x in pods])
            return True
    return False


def main():
    with (DEST/'supervisor.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while True:
            try:
                done=step()
                put(DEST/'supervisor.json',{'at':now(),'monitoring':not done})
                if done:
                    return
            except Exception as error:
                put(DEST/'supervisor.json',{'at':now(),'monitoring':True,
                    'error':f'{type(error).__name__}: {error}'})
                print('RECONCILE',str(error),flush=True)
            time.sleep(15)


if __name__=='__main__':
    main()
