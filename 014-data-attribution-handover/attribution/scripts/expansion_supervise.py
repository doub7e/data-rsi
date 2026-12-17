"""Monitor only this pair of scheduled generation jobs, then arrange the exact-byte review."""
import os,sys,time
from common import ROOT,run_path,get,put,state,now
from supervise import jobs,archive,call,PROJECT
run='outcome-expansion-transfer';d=run_path(run)
base='lorif-expansion-transfer-'
names=[base+'b300-1203',base+'h200-1203']
grade_job='lorif-expansion-grade-1203'
deadline=time.monotonic()+18*3600
while time.monotonic()<deadline:
    try:
        cluster=jobs()
        proof=d/'generation-runtime.json'
        if proof.exists():
            host=get(proof)['container']
            winners=[n for n in names if host.startswith(n+'-')]
            if len(winners)==1:
                win=winners[0]
                for n in names:
                    p=cluster.get(n)
                    if n==win or p is None:continue
                    if not p or all(x['status']['phase'] in ('Pending','Succeeded','Failed') for x in p):
                        if p:archive(p,run)
                        print('release other',n,call(['runai','delete','job',n,'-p',PROJECT]),flush=True)
                m=get(d/'run.json')
                if (m.get('job') or {}).get('name')!=win:
                    m['job']={'provider':'runai','namespace':'runai-cvlab-shuli','name':win};put(d/'run.json',m)
        if (d/'generation-complete.json').exists():
            assert len(list((d/'outputs').glob('*.json')))==len(get(d/'plan.json')['cases'])
            if grade_job not in cluster and not (d/'graded-files.json').exists():
                cmd=get(run_path('behavior-scale-comparison')/'attempts/lorif-scale-final-figure-cpu-1203.json')['command']
                cmd[cmd.index('--name')+1]=grade_job;cmd[cmd.index('--cpu')+1]='1';cmd[cmd.index('--memory')+1]='2G'
                cmd[-1]=str(ROOT/'scripts/expansion_transfer_grade.py').replace('/mnt/cvlab/scratch','/scratch',1)
                put(d/'attempts'/(grade_job+'.json'),{'command':cmd,'at':now()})
                print('score',call(cmd,90),flush=True)
            for n in names:
                p=cluster.get(n)
                if p and all(x['status']['phase'] in ('Succeeded','Failed') for x in p):
                    archive(p,run);print('release generated',n,call(['runai','delete','job',n,'-p',PROJECT]),flush=True)
            if (d/'graded-files.json').exists():break
        if any(p and all(x['status']['phase']=='Failed' for x in p) for p in [cluster.get(n) for n in [*names,grade_job]]):
            print('one candidate failed; inspect logs',flush=True)
        time.sleep(30)
    except (OSError,RuntimeError) as exc:
        print(type(exc).__name__,str(exc)[:400],flush=True);time.sleep(30)
