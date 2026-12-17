"""Advance the registered top-three intervention at the H200-to-CPU boundary."""
import time,fcntl
from common import get,put,ROOT,now,run_path,state
from supervise import call,jobs,archive,PROJECT
R='top-readback-edits';D=run_path(R)
GPU='lorif-top-readback-edits-1204';CPU='lorif-top-edit-score-1204'
def step():
    cluster=jobs()
    for name,marker in [(GPU,'training-vectors.json'),(CPU,'complete.json')]:
        pods=cluster.get(name,[]);ph=[p['status']['phase'] for p in pods]
        if not pods:continue
        if (D/marker).is_file() and all(x=='Succeeded' for x in ph):
            archive(pods,R);response=call(['runai','delete','job',name,'-p',PROJECT])
            put(D/'attempts'/f'{name}.released.json',{'at':now(),'response':response})
        elif not (D/marker).is_file() and all(x in ('Succeeded','Failed') for x in ph):
            archive(pods,R);put(D/'last-terminal-check.json',{'job':name,'phases':ph,'at':now()})
    if (D/'complete.json').exists():return CPU not in jobs() and GPU not in jobs()
    if not all(p.is_file() for p in [D/'training-vectors.json',run_path('top-readback-sides')/'preconditioned.json']):return False
    intent=D/'attempts'/f'{CPU}.json'
    if not intent.is_file() and CPU not in cluster:
        cmd=get(run_path('behavior-scale-comparison')/'attempts/lorif-scale-final-figure-cpu-1203.json')['command']
        cmd[cmd.index('--name')+1]=CPU;cmd[-1]=str(ROOT/'scripts/top_readback_edit_score.py').replace('/mnt/cvlab/scratch','/scratch',1)
        put(intent,{'command':cmd,'at':now()})
        print(call(cmd,90),flush=True)
        m=get(D/'run.json');m['job']={'provider':'runai','name':CPU,'namespace':'runai-cvlab-shuli'};put(D/'run.json',m)
        state(R,'queued','scoring_edited_train_vectors',job=CPU)
    return False
if __name__=='__main__':
    with (D/'controller.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while True:
            try:
                if step():break
            except Exception as ex:put(D/'controller-error.json',{'at':now(),'error':str(ex)})
            time.sleep(30)

