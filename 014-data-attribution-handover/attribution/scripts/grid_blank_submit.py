from common import ROOT,get,now,put,run_path,state
from supervise import call,jobs
r='behavior-blank-loop-screen'
d=run_path(r)
job='lorif-blank-source-1203'
m=get(d/'run.json')
m['job']={'name':job,'namespace':'runai-cvlab-shuli','provider':'runai'}
m['artifacts'].append({'path':f'runs/{r}/source-screen.json','label':'实际监督区间、逐例重复 token 及长度基数'})
put(d/'run.json',m)
cmd=get(run_path('behavior-scale-comparison')/'attempts/lorif-scale-final-figure-cpu-1203.json')['command']
cmd[cmd.index('--name')+1]=job
cmd[cmd.index('--cpu')+1]='2'
cmd[cmd.index('--memory')+1]='10G'
cmd[-1]=str(ROOT/'scripts/grid_blank_scan.py').replace('/mnt/cvlab/scratch','/scratch',1)
if job not in jobs():
    put(d/'attempts'/f'{job}.json',{'at':now(),'command':cmd});print(call(cmd,90),flush=True)
state(r,'queued','scan_exact_supervised_training_targets',job=job)
