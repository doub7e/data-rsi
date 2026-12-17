"""Aggregate paired before/after likelihoods with task-level uncertainty."""
from collections import defaultdict,Counter
import csv
import numpy as np
from common import run_path,get,put,finish,progress
from sft_environment_report import ci
D=run_path('sft-observation-confirmation')
PARTS=['all','first_two','thought','thought_lead','thought_after_16','analysis','plan','command','other',
       'command_first_line','multiline_remainder','heredoc_program_body','thought_not_copied','thought_after_16_not_copied','command_not_copied','command_first_line_not_copied','heredoc_program_body_not_copied']
def summarize():
    data=get(D/'pairs.json')['training'];sources=defaultdict(lambda:defaultdict(list));corr=defaultdict(lambda:defaultdict(list))
    pooled=defaultdict(lambda:[0,0.,0.]);rows=[];excluded=Counter();n_used=0
    for pair in data:
        group=pair['group'];task=pair['task_label'] or group
        b=get(D/'before-sources'/(group+'.json'));s=get(D/'after-sources'/(group+'.json'))
        assert b['signature']==s['signature']
        if b['skipped'] or s['skipped']:
            assert b['skipped']==s['skipped'];excluded[b['skipped']]+=1;continue
        maps=[{(x['i'],x['variant']):x for x in z['rows']} for z in [b,s]]
        assert maps[0].keys()==maps[1].keys()
        for key,r in maps[0].items():assert r['input_sha256']==maps[1][key]['input_sha256']
        n_used+=1
        for part in PARTS:
            vals=[]
            for i in (0,1):
                v=maps[0][i,'actual']['loss'][part];w=maps[1][i,'actual']['loss'][part];assert v[0]==w[0]
                if v[0]:
                    pooled[part][0]+=v[0];pooled[part][1]+=v[1];pooled[part][2]+=w[1]
                    vals.append([v[1]/v[0],w[1]/v[0]])
            if vals:
                y=np.asarray(vals).mean(axis=0);sources['native/'+part][task].append(y.tolist())
        for name,base,alternative in [('observation','actual','obs'),('equal_length_observation','equal_actual_obs','equal_swap_obs'),
                                      ('thought','actual','thought'),('equal_length_thought','equal_actual_thought','equal_swap_thought'),
                                      ('layout','actual','layout_only')]:
            fields=PARTS if name.endswith('observation') else ['command','command_not_copied','command_first_line','heredoc_program_body','heredoc_program_body_not_copied']
            for part in fields:
                whole=[];sides=[]
                for i in (0,1):
                    sc=[]
                    for m in maps:
                        if (i,base) not in m or (i,alternative) not in m:continue
                        a=m[i,base]['loss'][part];z=m[i,alternative]['loss'][part]
                        assert a[0]==z[0],(group,i,name,part,a[0],z[0])
                        if a[0]: sc.append((z[1]-a[1])/a[0])
                    if len(sc)==2:sides.append((i,sc));whole.append(sc)
                if len(whole)!=2:continue
                mean=np.mean(whole,axis=0);sources[name+'/'+part][task].append(mean.tolist())
                for i,sc in sides:corr[name+'/'+part+'/direction'+str(i)][task].append(sc)
                rows.append([group,task,pair['command_type'],name,part,float(mean[0]),float(mean[1]),float(mean[1]-mean[0])])
    def stats(collection):
        out={}
        for key,gs in collection.items():
            a=np.array([np.asarray(samples).mean(axis=0) for samples in gs.values()])
            out[key]={'pre':ci(a[:,0]),'post':ci(a[:,1]),'post_minus_pre':ci(a[:,1]-a[:,0]),'source_pairs':sum(map(len,gs.values()))}
        return out
    summary=stats(sources);directions=stats(corr)
    put(D/'comparison.json',{'paired':summary,'per_direction':directions,'pooled_real_target_loss':{
        k:{'tokens':a[0],'pre':a[1]/a[0],'post':a[2]/a[0],'per_token_gain':(a[1]-a[2])/a[0]} for k,a in pooled.items()},
        'eligible_sources':len(data),'used_sources':n_used,'excluded':dict(excluded),'unit':'task ID, then mean of sources then pair of both directions; CIs cluster resampled tasks',
        'semantics':'NLL increase after swapping. Exact matching of all scored command tokens and native token hashes in both checkpoints, with separate equal-length excerpt controls.'})
    with (D/'per-source.csv').open('w') as out:
        csv.writer(out).writerows([['source','task','prev_command_class','comparison','token_part','pre_gap','post_gap','post_minus_pre']]+rows)
    metrics={'eligible_sources':len(data),'evaluated_sources':n_used,'distinct_task_ids':len({p['task_label'] for p in data})}
    for name in ['observation/command','equal_length_observation/command','observation/thought_after_16','equal_length_observation/thought_after_16','thought/command','equal_length_thought/command','layout/command']:
        if name in summary:metrics[name.replace('/','_')+'_post_minus_pre']=summary[name]['post_minus_pre']['mean']
    progress(D.name,n_used,len(data),'complete_all_eligible_sources_including_documented_exclusions')
    finish(D.name,{'metrics':metrics,'table':'comparison.json','all_source_gaps':'per-source.csv'})
    print(metrics,flush=True)
if __name__=='__main__':summarize()

