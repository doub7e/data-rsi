"""Advance already registered native/gradient runs and release only their dedicated workers."""
import subprocess,sys,time,fcntl
from common import ROOT,get,put,run_path,now,state
from supervise import jobs,call,archive,PROJECT,NS
from next_action_extra_admin import BAL,NAT
B=run_path(BAL);N=run_path(NAT);GPU='lorif-sft-blind-gram-r1-1204';CPU='lorif-sft-gram-summary-1204'

def step():
    cluster=jobs()
    if (N/'responses.jsonl').exists() and not (N/'complete.json').exists():
        subprocess.run([sys.executable,str(ROOT/'scripts/next_action_deliberation_report.py')],check=True)
    if (B/'grams.json').exists() and not (B/'complete.json').is_file() and CPU not in cluster and not (B/'attempts'/f'{CPU}.json').exists():
        cmd=get(run_path('top-readback-edits')/'attempts/lorif-top-edit-score-1204.json')['command']
        cmd[cmd.index('--name')+1]=CPU
        cmd[-2:]=['/bin/bash',str(ROOT/'scripts/run_sft_gradient_balance_finish.sh').replace('/mnt/cvlab/scratch','/scratch',1)]
        put(B/'attempts'/f'{CPU}.json',{'at':now(),'command':cmd});print(call(cmd,90),flush=True)
    for name,d,marker in [(GPU,B,'grams.json'),(CPU,B,'gradient-shares.png')]:
        pods=cluster.get(name,[]);ph=[p['status']['phase'] for p in pods]
        if pods and all(q in ('Failed','Succeeded') for q in ph):
            archive(pods,d.name)
            if name==GPU and (N/'responses.jsonl').is_file() and (d/marker).exists() or name==CPU and (d/marker).exists():
                put(d/'attempts'/f'{name}.released.json',{'at':now(),'response':call(['runai','delete','job',name,'-p',PROJECT])})
            else:put(d/'terminal-without-mark.json',{'at':now(),'job':name,'phases':ph})
    return (B/'complete.json').is_file() and (N/'complete.json').is_file() and (B/'gradient-shares.png').exists() and GPU not in jobs() and CPU not in jobs()
if __name__=='__main__':
    with (B/'controller.lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while True:
            try:
                if step():break
            except Exception as e:put(B/'controller-error.json',{'at':now(),'message':str(e)})
            time.sleep(25)

