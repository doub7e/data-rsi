"""Small RunAI launcher. Use scoped immutable configs and a separate ID per stage."""
import sys
from common import ROOT,get,now,put,run_path,state
from supervise import call,jobs
from supervise_behavior_scale import b300_cmd
prefix,mode=sys.argv[1:3]
if prefix not in ('outcome-field-selection','outcome-quote','outcome-quote-support'):raise ValueError(prefix)
short={'outcome-field-selection':'field','outcome-quote':'quote','outcome-quote-support':'qvar'}[prefix]
suffix={'h200':'attribution','b300':'b300','review-h':'retrieval','review-b':'retrieval'}[mode]
stage=prefix+'-'+suffix;dest=run_path(stage);name=f'lorif-outcome-{short}-{mode}-1203'
entry=lambda f:str(ROOT/'scripts'/f).replace('/mnt/cvlab/scratch','/scratch',1)
if mode=='b300':
    assert (run_path(prefix+'-attribution')/'complete.json').is_file()
    cmd=b300_cmd(name);cmd[-1]=entry('run_outcome_b300.sh');cmd.append(prefix)
elif mode=='h200':
    cmd=get(run_path('behavior-scale-equivalent-attribution')/'attempts/lorif-equivalent-h200-1203.json')['command']
    cmd[-1]=entry('run_outcome_h200.sh');cmd.append(prefix)
else:
    cmd=get(run_path('behavior-scale-comparison')/'attempts/lorif-scale-final-figure-cpu-1203.json')['command']
    cmd[-1]=entry('outcome_field_review.py' if short=='field' else ('outcome_quote_support_review.py' if short=='qvar' else 'outcome_quote_review.py'))
    cmd.append(prefix+('-attribution' if mode=='review-h' else '-b300'))
cmd[cmd.index('--name')+1]=name
if not (mode.startswith('review')):
    m=get(dest/'run.json');m['job']={'name':name,'provider':'runai','namespace':'runai-cvlab-shuli'};put(dest/'run.json',m)
if name not in jobs() and not (dest/'attempts'/f'{name}.json').exists():
    put(dest/'attempts'/f'{name}.json',{'at':now(),'command':cmd})
    print(call(cmd,90))
    if not mode.startswith('review'):state(stage,'queued','submitted',job=name)

