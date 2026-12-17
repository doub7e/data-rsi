from top_readback_whitespace_plan import D,R,JOB
from common import ROOT,get,put,now,run_path,state
from supervise import call,jobs
r=ROOT/'scripts/run_top_readback_whitespace.sh'
assert len(get(D/'variants.json'))==8 and r.is_file()
cmd=get(run_path('behavior-scale-equivalent-attribution')/'attempts/lorif-equivalent-h200-1203.json')['command']
cmd[cmd.index('--name')+1]=JOB
cmd[-1]=str(r).replace('/mnt/cvlab/scratch','/scratch',1)
m=get(D/'run.json');m['job']={'provider':'runai','name':JOB,'namespace':'runai-cvlab-shuli'};put(D/'run.json',m)
if not (D/'complete.json').exists() and JOB not in jobs():
    put(D/'attempts'/f'{JOB}.json',{'at':now(),'command':cmd})
    print(call(cmd,90));state(R,'queued','submitted',job=JOB)
