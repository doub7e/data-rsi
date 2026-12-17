"""Finish auxiliary figures and verifications without placing results outside the experiment."""
import time,fcntl,subprocess
from pathlib import Path
from common import ROOT,run_path,get,put,now,state
from supervise import call,jobs,archive,PROJECT
D=run_path('lorif-reasoning-audit')
def submit_cpu(name,args):
    base=get(run_path('behavior-scale-comparison')/'attempts/lorif-scale-final-figure-cpu-1203.json')['command']
    base[base.index('--name')+1]=name;base[-2:]=['/bin/bash',str(ROOT/'scripts/run_lorif_final_plot.sh').replace('/mnt/cvlab/scratch','/scratch',1),*args]
    a=D/'attempts'/f'{name}.json'
    put(a,{'at':now(),'command':base});print(call(base,90),flush=True)
def close_job(cluster,name,stage):
    pods=cluster.get(name,[])
    if pods and all(p['status']['phase']=='Succeeded' for p in pods):
        archive(pods,stage)
        rep=call(['runai','delete','job',name,'-p',PROJECT],45)
        put(run_path(stage)/'attempts'/f'{name}.released.json',{'at':now(),'response':rep})
def tick():
    cp=jobs();waiting=[];issues={}
    modes=[('wide','lorif-projection-all-blocks','lorif-wide-proof-1204','mixed-widths.json'),
           ('confirm','sft-observation-confirmation','lorif-survey-plot-1204','environment.png')]
    for mode,n,job,final in modes:
        d=run_path(n)
        if not (d/'complete.json').exists():waiting.append(n);continue
        if (d/final).exists() and (d/'REPORT.md').exists() and (d/('projection.png' if mode=='wide' else 'environment.png')).exists():
            close_job(cp,job,D.name);continue
        pods=cp.get(job,[])
        if not pods and job not in cp and not (D/'attempts'/f'{job}.json').exists():submit_cpu(job,[mode])
        elif pods and all(p['status']['phase'] in ('Failed','Succeeded') for p in pods):
            archive(pods,D.name);issues[job]='terminal; verify helper logs and filesystem propagation'
        waiting.append(n)
    extras=[('lorif-ground-survey-prep-1204','sft-observation-confirmation','pairs.json'),
            ('lorif-exact-report-early-1204','lorif-reasoning-audit',None),
            ('lorif-proj-lambda-units-1204','lorif-projection-reference','lambda-check.json')]
    for job,stage,artifact in extras:
        if artifact is None or (run_path(stage)/artifact).exists():close_job(cp,job,stage)
    b=run_path('lorif-b300-trajectory-rank')
    if (b/'run.json').exists():
        job=get(b/'run.json').get('job',{}).get('name')
        if (b/'complete.json').exists():
            if not (b/'REPORT.md').exists():subprocess.run(['/usr/bin/python',str(ROOT/'scripts/lorif_b300_storage_report.py')],cwd=ROOT,check=True)
            if job:close_job(cp,job,b.name)
        else:
            waiting.append(b.name);pods=cp.get(job,[])
            if pods and all(p['status']['phase'] in ('Failed','Succeeded') for p in pods):
                archive(pods,b.name);issues[job]='terminal before result'
    put(D/'post-control.json',{'checked_at':now(),'pending':waiting,'needs_attention':issues})
    return not waiting
if __name__=='__main__':
    with (D/'post-control.lock').open('a') as fp:
        fcntl.flock(fp,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while True:
            try:
                if tick():break
            except Exception as e:put(D/'post-control-error.json',{'at':now(),'error':str(e)})
            time.sleep(45)

