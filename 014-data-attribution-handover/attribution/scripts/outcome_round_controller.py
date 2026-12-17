"""Launch dependent B300 and CPU reviews, archive terminal workers from this round only."""
from common import ROOT,get,now,put,run_path
from supervise import archive,call,jobs,PROJECT
from pathlib import Path
import subprocess,sys,time,fcntl

PARENT=run_path('outcome-audit-round2')
def run():
    cluster=jobs(); pending=[]; faulty=[]
    for pref,tag in [('outcome-field-selection','field'),('outcome-quote','quote'),('outcome-quote-support','qvar')]:
        H=run_path(pref+'-attribution');B=run_path(pref+'-b300');R=run_path(pref+'-retrieval')
        gold=(R/'label-counts.json' if tag=='field' else run_path('outcome-quote-gold')/'label-summary.json')
        stages=[
          ('h200',H,H/'complete.json',False),('b300',B,B/'complete.json',(H/'complete.json').is_file()),
          ('review-h',R,R/(H.name+'.json'),(H/'complete.json').is_file() and gold.is_file()),
          ('review-b',R,R/(B.name+'.json'),(B/'complete.json').is_file() and gold.is_file())]
        if tag=='field':stages.append(('cpu',R,gold,False))
        for mode,d,out,allowed in stages:
            name=f'lorif-outcome-{tag}-{mode}-1203'; attempt=d/'attempts'/f'{name}.json'
            pods=cluster.get(name,[]); health=[p['status'].get('phase') for p in pods]
            if out.is_file() and pods and all(q=='Succeeded' for q in health):
                archive(pods,d.name)
                response=call(['runai','delete','job',name,'-p',PROJECT])
                put(d/'attempts'/f'{name}.released.json',{'at':now(),'response':response})
            elif not out.is_file():
                if pods and all(q in ('Succeeded','Failed') for q in health):
                    archive(pods,d.name);faulty.append({'stage':name,'phase':health,'output':str(out)})
                elif allowed and not pods and not attempt.exists():
                    subprocess.run([sys.executable,str(ROOT/'scripts/outcome_submit.py'),pref,mode],check=True,timeout=130)
                pending.append(name)
    put(PARENT/'controller.json',{'checked_at':now(),'pending':pending,'terminal_without_result':faulty})
    return not pending

if __name__=='__main__':
    with (PARENT/'controller.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while True:
            try:
                if run():break
            except Exception as e:put(PARENT/'controller-error.json',{'at':now(),'error':str(e)})
            time.sleep(30)

