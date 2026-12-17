"""Summarize matched native decisions with the source trajectory or held-apart task as the unit."""
import json
import numpy as np
from common import get,put,run_path,progress,finish
D=run_path('sft-environment-to-action')
FIELDS=('thought','analysis','plan','command','other','all','thought_not_copied','analysis_not_copied','plan_not_copied','command_not_copied','first_two','after_first_two','thought_after_first_two')

def ci(values):
    a=np.asarray(values,dtype=np.float64)
    if not len(a):return {'n':0,'mean':None}
    b=np.random.default_rng(420204).choice(a,(2000,len(a)),replace=True).mean(axis=1)
    return {'n':len(a),'mean':float(a.mean()),'median':float(np.median(a)),'positive':int((a>0).sum()),
            'ci95':[float(np.quantile(b,.025)),float(np.quantile(b,.975))] if len(a)>=3 else None}

def load(tag):
    return {tuple(x['key']):x['loss'] for x in (json.loads(l) for l in (D/(tag+'.jsonl')).open())}
def L(d,k,mask):
    x=d[k][mask]
    return x['loss_sum']/x['n'] if x['n'] else None

def summarize():
    data={s:load(s) for s in ('before','after')};assert data['before'].keys()==data['after'].keys()
    plan=get(D/'pairs.json')
    task={ (p,x['group']): x.get('task',x['group']) for p,t in [('train','training'),('benchmark','benchmark')] for x in plan[t] }
    blind={}
    for mask in FIELDS:
        rows=[]
        for k in data['before']:
            if k[0]!='random' or not data['before'][k][mask]['n']:continue
            before=L(data['before'],k,mask);after=L(data['after'],k,mask)
            rows.append((before,after,data['after'][k][mask]['n']))
        if rows:
            a=np.array(rows)
            blind[mask]={'turns':len(rows),'tokens':int(a[:,2].sum()),'pre':float(np.average(a[:,0],weights=a[:,2])),
                         'post':float(np.average(a[:,1],weights=a[:,2])),'gain_per_distinct_source':ci(a[:,0]-a[:,1])}
    per_source=[];agg={}
    for pool in ('train','benchmark'):
        groups=sorted({k[1] for k in data['before'] if k[0]==pool})
        for mode,left,right in [('swap_observation','obs','actual'),('swap_thought','thought','actual'),
                                ('swap_analysis_plan','explicit','actual'),('swap_all_reasoning_text','both_text','actual'),
                                ('empty_thought','empty_thought','actual'),('swap_observation_with_wrong_thought','thought_obs','thought'),('same_length_observation','equal_swap_obs','equal_actual_obs'),('same_length_thought','equal_swap_thought','equal_actual_thought'),('layout_only','layout_only','actual')]:
            fields=FIELDS if mode in ('swap_observation','same_length_observation') else ('command','command_not_copied')
            for mask in fields:
                by_unit={}
                for g in groups:
                    values={}
                    for tag in data:
                        d=data[tag];gaps=[]
                        for i in [0,1]:
                            a=(pool,g,i,left);b=(pool,g,i,right)
                            if a not in d or b not in d:continue
                            va=L(d,a,mask);vb=L(d,b,mask)
                            if va is not None and vb is not None:gaps.append(va-vb)
                        if len(gaps)==2:values[tag]=sum(gaps)/2
                    if len(values)==2:
                        unit=task[pool,g];by_unit.setdefault(unit,[]).append(values)
                        per_source.append({'pool':pool,'source':g,'unit':unit,'mode':mode,'part':mask,**values,'change':values['after']-values['before']})
                if by_unit:
                    ls=[[np.mean([v[tag] for v in vals]) for tag in ['before','after']] for vals in by_unit.values()]
                    a=np.array(ls)
                    agg.setdefault(pool,{}).setdefault(mode,{})[mask]={'before':ci(a[:,0]),'after':ci(a[:,1]),'change':ci(a[:,1]-a[:,0]),
                       'unit':'source training row' if pool=='train' else 'distinct benchmark task; trial gaps averaged within task'}
    stops={}
    for tag in data:
        x=get(D/(tag+'-stop.json'))
        for k in x:
            if not k.endswith('_pass_true'):continue
            stem=k[:-len('_pass_true')]
            odds=lambda flag:x[stem+'_'+flag+'_false']-x[stem+'_'+flag+'_true']
            stops.setdefault(stem,{})[tag]={'pass_log_odds':odds('pass'),'fail_log_odds':odds('fail'),'pass_minus_fail':odds('pass')-odds('fail')}
    for v in stops.values():v['change_after_sft']=v['after']['pass_minus_fail']-v['before']['pass_minus_fail']
    put(D/'comparison.json',{'blind_nll':blind,'matched':agg,'stop_probe':stops,'complete_input_variants':len(data['before']),
          'conventions':'Positive swap gap: observed true response more probable in actual condition. Positive after-minus-before gap: stronger sensitivity after SFT. Natural reference actions are observed, not universally optimal.'})
    put(D/'per-source.json',per_source)
    counts={p:len({k[1] for k in data['before'] if k[0]==p}) for p in ['train','benchmark','random']}
    metrics={'training_pairs':counts['train'],'benchmark_trial_pairs':counts['benchmark'],'random_training_turns':counts['random'],
             'checkpoint_forwards_each':len(data['before']),'graded_stopping_tasks':len(stops)//2}
    for pool in agg:
        for mode,part in [('swap_observation','thought'),('swap_observation','command'),('swap_thought','command'),('swap_analysis_plan','command')]:
            x=agg[pool].get(mode,{}).get(part)
            if x:metrics[pool+'_'+mode+'_'+part+'_gain_change']=x['change']['mean']
    progress(D.name,2,2,'paired_checkpoint_evaluation_complete')
    finish(D.name,{'metrics':metrics,'comparison':'comparison.json','evidence':'per-source.json'})
    print(json.dumps(metrics),flush=True)
if __name__=='__main__':summarize()

