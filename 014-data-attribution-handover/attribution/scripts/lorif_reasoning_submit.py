"""Run only the named, previously registered diagnostics. The jump host submits and watches."""
import sys,os,subprocess
from common import ROOT,CONFIG,get,put,now,run_path,state
from supervise import ENV,call,jobs,PROJECT
STAGES={'confirm':('sft-observation-confirmation','lorif-ground-survey-1204',1,8,'72G','sft_observation_confirm.py',['compute']),
        'all':('lorif-projection-all-blocks','lorif-proj-full-1204',1,8,'112G','projection_all36.py',['compute']),
        'census':('sft-thought-supervision','lorif-trace-census-1204',0,6,'24G','sft_thought_census.py',[]),
        'proj':('lorif-projection-reference','lorif-proj-exact-1204',1,8,'112G','lorif_projection_reference.py',['compute']),
        'model':('sft-environment-to-action','lorif-ground-next-1204',1,6,'48G','sft_environment_model.py',[])}
def submit(mode,attempt=0):
    r,base,gpu,cpu,mem,script,args=STAGES[mode];n=base+(f'-r{attempt}' if attempt else '')
    d=run_path(r)
    if (d/'complete.json').exists():return
    if mode=='confirm' and not ((run_path('sft-environment-to-action')/'complete.json').exists() and (d/'pairs.json').exists()):return
    if mode=='proj':
        if not (run_path('top-readback-edits')/'complete.json').exists():return
        subprocess.run([sys.executable,str(ROOT/'scripts/lorif_projection_reference.py'),'prepare'],check=True,cwd=ROOT)
    if mode=='model' and not (run_path('sft-thought-supervision')/'complete.json').exists():return
    cmd=['runai','submit','-p',PROJECT,'--name',n,'--image',CONFIG['image'],'--image-pull-policy','IfNotPresent','--gpu',str(gpu),'--cpu',str(cpu),'--memory',mem,
         '--backoff-limit','0','--run-as-uid','223974','--run-as-gid','11166','--existing-pvc','claimname=cvlab-scratch,path=/scratch',
         '--environment','USER=shuli','--environment','LOGNAME=shuli']
    if gpu:cmd+=['--node-pools','h200','--large-shm']
    cmd+=['--command','--','/bin/bash',str(ROOT/'scripts/run_reasoning_audit.sh').replace('/mnt/cvlab/scratch','/scratch',1),r,script,*args]
    if n in jobs():return
    marker=d/'attempts'/f'{n}.json'
    if marker.exists() and get(marker).get('confirmed'):return
    intent={'at':now(),'command':cmd,'attempt':attempt}
    put(marker,intent)
    m=get(d/'run.json');m['job']={'name':n,'provider':'runai','namespace':'runai-cvlab-shuli','attempt':attempt};put(d/'run.json',m)
    print(call(cmd,90),flush=True);put(marker,{**intent,'confirmed':True})
    state(r,'queued','submitted',job=n,attempt=attempt)
if __name__=='__main__':submit(sys.argv[1],int(sys.argv[2]) if len(sys.argv)>2 else 0)

