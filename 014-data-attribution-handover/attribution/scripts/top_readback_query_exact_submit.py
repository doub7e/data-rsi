from common import *
from supervise import jobs,call
d=run_path('top-readback-query-whitespace')
name='lorif-rank3-exact-query-cpu-1204'
assert (d/'complete.json').exists() and (run_path('lorif-exact-heads')/'preconditioned-train.json').is_file()
m=get(d/'run.json')
for label,p in [('逐格同阻尼完整 Gram 核对','runs/top-readback/QUERY-EDITS-EXACT.md'),('精确逆算的各回复分数','runs/top-readback/query-edits-exact.json')]:
 if all(a['path']!=p for a in m['artifacts']):m['artifacts'].append({'label':label,'path':p})
put(d/'run.json',m)
cmd=get(run_path('behavior-scale-comparison')/'attempts/lorif-scale-final-figure-cpu-1203.json')['command']
cmd[cmd.index('--name')+1]=name;cmd[-1]=str(ROOT/'scripts/top_readback_query_exact_cpu.py').replace('/mnt/cvlab/scratch','/scratch',1)
if name not in jobs() and not (run_path('top-readback')/'query-edits-exact.json').exists():
 put(d/'attempts'/f'{name}.json',{'at':now(),'command':cmd})
 print(call(cmd,90))
