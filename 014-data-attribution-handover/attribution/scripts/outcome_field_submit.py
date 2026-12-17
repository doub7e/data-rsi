from common import ROOT,get,put,run_path,now,state
from supervise import call,jobs
import sys
family='outcome-field-selection'
mode=sys.argv[1]
names={'h200':(family+'-attribution','lorif-outcome-field-h200-1203'),'cpu':(family+'-retrieval','lorif-outcome-field-cpu-1203'),'b300':(family+'-b300','lorif-outcome-field-b300-1203')}
r,job=names[mode];d=run_path(r)
assert (run_path('outcome-audit-round2')/'PROTOCOL.md').stat().st_size>0
if mode=='cpu':
 a=get(run_path('behavior-scale-comparison')/'attempts/lorif-scale-final-figure-cpu-1203.json')['command'];a[-1]=str(ROOT/'scripts/outcome_field_gold.py').replace('/mnt/cvlab/scratch','/scratch',1)
else:
 a=get(run_path('behavior-scale-equivalent-attribution')/'attempts/lorif-equivalent-h200-1203.json')['command'];a[a.index('--node-pools')+1]=mode
 a[-1]=str(ROOT/f'scripts/run_outcome_field_{mode}.sh').replace('/mnt/cvlab/scratch','/scratch',1)
a[a.index('--name')+1]=job
m=get(d/'run.json');m['job']={'name':job,'namespace':'runai-cvlab-shuli','provider':'runai'};put(d/'run.json',m)
if job not in jobs() and not (d/'complete.json').exists():
 put(d/'attempts'/f'{job}.json',{'at':now(),'command':a});print(call(a,90));state(r,'queued','submitted',job=job)

