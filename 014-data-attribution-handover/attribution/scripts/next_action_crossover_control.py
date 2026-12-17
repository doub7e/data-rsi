"""Submit the pre-registered paired decision probe after verifying both actions."""
import subprocess,sys,time,fcntl,json
from pathlib import Path
from common import ROOT,get,now,put,run_path,state
from supervise import call,jobs,archive,PROJECT,NS
from next_action_crossover_admin import R,D
job='lorif-next-action-model-h200-1204'
def main():
    if not (D/'verified-states.json').exists():return False
    if not (D/'panel.json').exists():
        subprocess.run([sys.executable,str(ROOT/'scripts/next_action_crossover_panel.py')],check=True,timeout=60)
    cluster=jobs()
    if (D/'complete.json').exists():
        if job in cluster and cluster[job] and all(p['status']['phase']=='Succeeded' for p in cluster[job]):
            archive(cluster[job],R);put(D/'attempts'/f'{job}.released.json',{'at':now(),'response':call(['runai','delete','job',job,'-p',PROJECT])})
        return job not in jobs()
    ps=cluster.get(job,[])
    if ps and all(p['status']['phase'] in ('Succeeded','Failed') for p in ps):
        archive(ps,R)
        put(D/'last-terminal.json',{'phases':[p['status']['phase'] for p in ps],'at':now()})
    if job not in cluster and not (D/'attempts'/f'{job}.json').exists():
        src=get(run_path('top-readback-edits')/'attempts/lorif-top-readback-edits-1204.json')['command'];src[src.index('--name')+1]=job
        src[-1]=str(ROOT/'scripts/run_next_action_crossover.sh').replace('/mnt/cvlab/scratch','/scratch',1)
        m=get(D/'run.json');m['job']={'provider':'runai','namespace':NS,'name':job};put(D/'run.json',m)
        put(D/'attempts'/f'{job}.json',{'at':now(),'command':src});print(call(src,90),flush=True)
        state(R,'queued','paired_checkpoint_evaluation',job=job)
    return False
if __name__=='__main__':
    with (D/'controller.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while True:
            try:
                if main():break
            except Exception as exc:put(D/'controller-error.json',{'at':now(),'message':str(exc)})
            time.sleep(25)

