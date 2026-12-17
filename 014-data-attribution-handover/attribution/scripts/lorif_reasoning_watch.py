"""Monitor this round's three registered diagnostics, preserve terminal logs, retry preemptions."""
import fcntl
import time
from common import ROOT,run_path,get,put,now,state
from lorif_reasoning_submit import STAGES,submit
from supervise import call,jobs,archive,PROJECT
D=run_path('lorif-reasoning-audit')
def tick():
    current=jobs();done=[];pending={};issues={}
    for mode,(r,base,*_) in STAGES.items():
        d=run_path(r);m=get(d/'run.json');j=m.get('job',{});n=j.get('name',base)
        ps=current.get(n,[]);ph=[p['status'].get('phase') for p in ps]
        terminal=ps and all(x in ('Failed','Succeeded') for x in ph)
        if (d/'complete.json').exists():
            done.append(mode)
            if terminal:
                archive(ps,r);resp=call(['runai','delete','job',n,'-p',PROJECT],45)
                put(d/'attempts'/f'{n}.released.json',{'at':now(),'response':resp})
            continue
        st=get(d/'state.json');pending[mode]={'job':n,'phase':ph,'state':st}
        if terminal:
            # The process writes its result atomically to NAS; permit status propagation before diagnosing.
            flag=d/'attempts'/f'{n}.terminal_seen.json'
            if not flag.exists():put(flag,{'clock':time.time(),'at':now()});continue
            if time.time()-get(flag)['clock']<45:continue
            if not (d/'attempts'/f"{ps[0]['metadata']['name']}.cluster.json").exists():archive(ps,r)
            statuses=[v.get('state',{}).get('terminated',{}) for p in ps for v in p.get('status',{}).get('containerStatuses',[])]
            transient=any(p.get('status',{}).get('reason') in ('Evicted','Shutdown','Preempted','NodeLost') for p in ps) or any(v.get('exitCode') in (137,143) and v.get('reason')!='OOMKilled' for v in statuses)
            if transient and j.get('attempt',0)<3:
                call(['runai','delete','job',n,'-p',PROJECT])
                submit(mode,j.get('attempt',0)+1)
            else:issues[mode]={'job':n,'phase':ph,'process':st,'container':[v.get('reason') for v in statuses]}
        elif not ps and n not in current:
            if j and (d/'attempts'/f'{n}.json').exists() and get(d/'attempts'/f'{n}.json').get('confirmed'):
                issues[mode]='Submitted job absent; inspect before resubmission'
            else:submit(mode,j.get('attempt',0))
    put(D/'controller.json',{'checked_at':now(),'done':done,'pending':pending,'needs_attention':issues})
    return len(done)==len(STAGES)
if __name__=='__main__':
    with (D/'controller.lock').open('a') as fp:
        fcntl.flock(fp,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while True:
            try:
                if tick():break
            except Exception as e:put(D/'controller-error.json',{'at':now(),'type':type(e).__name__,'error':str(e)})
            time.sleep(45)

