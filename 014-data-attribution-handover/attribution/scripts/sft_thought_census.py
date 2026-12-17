"""Count frozen SFT tokens, and construct same-command, different-observation pairs."""
import json
import hashlib
import re
from collections import Counter,defaultdict
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from transformers import AutoTokenizer
from common import ROOT,CONFIG,get,put,run_path,sha,state,progress,finish
from sft_thought_segments import CLASSES,segments,commands,observation,observed_words,token_labels
D=run_path('sft-thought-supervision');E=run_path('sft-environment-to-action')

def digest(*parts):
    return hashlib.sha256(json.dumps(parts,ensure_ascii=False,sort_keys=True).encode()).hexdigest()

def family(cmd):
    s=' '.join(cmd).lower()
    if re.search(r'\bpytest\b|\bunittest\b|\btest_[a-z0-9_-]*\.py\b|\bpython3? /tmp/test',s):return 'test'
    if re.search(r'(^|\s)(cat|head|tail|sed|grep|rg)\s',s):return 'read'
    if re.search(r'(^|\s)(ls|find|pwd|git diff)(\s|$)',s):return 'inspect'
    return 'other'

def eligible_pairs(records,group,source):
    prior=defaultdict(list);selections=[]
    for rec in records:
        i=rec['i'];key=rec['cmd']
        if not key or len(key)>4 or any(x in ('C-c','C-m','C-l','C-d') for x in key):continue
        if sum(map(len,key))>1600:continue
        if not (50<=len(rec['body'])<=18000):continue
        fs,obj=segments(rec['target'])
        if not obj or not any(k=='command' for k,_,_ in fs) or not any(k=='thought' and b-a>=20 for k,a,b in fs):continue
        if not any(k=='analysis' and b>a for k,a,b in fs) or not any(k=='plan' and b>a for k,a,b in fs):continue
        words=observed_words(rec['body']);rec['words']=words
        for last in prior[key][-6:]:
            if rec['header']!=last['header'] or rec['target']==last['target']:continue
            wd=last['words'];u=words|wd
            if len(words^wd)<3 or not u or len(words&wd)/len(u)>.95:continue
            ratio=(len(rec['body'])+1)/(len(last['body'])+1)
            if not .25<=ratio<=4:continue
            cmd1=commands(rec['target']);cmd2=commands(last['target'])
            if not cmd1 or not cmd2 or cmd1==cmd2:continue
            selections.append((digest('20261204',group,i,last['i']),last,rec))
        prior[key].append(rec)
    if not selections:return None
    _,a,b=min(selections,key=lambda x:x[0])
    records=[]
    for v in (a,b):
        prefix=v['prefix']() if callable(v['prefix']) else v['prefix']
        records.append({'prefix':prefix,'target':v['target'],'header':v['header'],'body':v['body'],
                        'i':v['i'],'turn':v.get('turn'),'source':v['file'],'jaccard_with_sibling':len(a['words']&b['words'])/len(a['words']|b['words'])})
    return {'group':str(group),'pool':source,'command_type':family(a['cmd']),'same_previous_command':a['cmd'],
            'pair':records,'selection_hash':digest('independent-1204',group),'eligible_pairs_in_source':len(selections)}

def best_pairs(items,limit):
    # Round robin is fixed by command type; one pair per source.
    boxes={f:iter(sorted((p for p in items if p['command_type']==f),key=lambda p:p['selection_hash'])) for f in ('test','read','inspect','other')}
    chosen=[]
    while len(chosen)<min(limit,len(items)):
        for box in boxes.values():
            item=next(box,None)
            if item:chosen.append(item)
            if len(chosen)>=limit:break
    return chosen

def from_benchmark():
    from behavior_scale_build_plan import target_render,clean_string
    items=[];reasons=Counter()
    for trial in get(run_path('tbv2-completion-rollouts')/'result.json')['trials']:
        base=trial.get('probe_calls');lst=[]
        if not base:continue
        for i,p in enumerate(sorted((ROOT/base).glob('call-*.json'))):
            raw=get(p);rep=raw['response']['choices'][0]
            if rep.get('finish_reason')!='stop':continue
            msgs=[{'role':m['role'],'content':m['content']} for m in raw['request']['messages']]
            if len(msgs)<3 or msgs[-1]['role']!='user' or msgs[-2]['role']!='assistant':continue
            obs=observation(msgs[-1]['content'])
            if not obs or sum(len(m['content']) for m in msgs)>55000:continue
            if not clean_string(rep['message'].get('content')):
                reasons['stopped_without_visible_response']+=1;continue
            current,_,_=target_render(rep['message'])
            lst.append({'i':i,'cmd':commands(msgs[-2]['content']),'prefix':msgs,'target':current,'header':obs[0],'body':obs[1],'file':str(p.relative_to(ROOT))})
        x=eligible_pairs(lst,trial['id'],'benchmark')
        if x:x['task']=trial['task'];items.append(x)
    put(E/'benchmark-screen.json',{'eligible_trials':len(items),'extra_exclusions':dict(reasons)})
    return items

def main():
    state(D.name,'running','counting_actual_supervised_tokens')
    state(E.name,'running','construct_real_same_command_pairs')
    tok=AutoTokenizer.from_pretrained(ROOT/get(run_path('assets')/'result.json')['model_path'],local_files_only=True)
    arrow=pa.ipc.open_file(pa.memory_map(str(run_path('prepare')/'rows.arrow'),'r')).read_all()
    byrow=defaultdict(list)
    with (run_path('prepare')/'turns.jsonl').open() as fp:
        for line in fp:
            t=json.loads(line);byrow[t['row']].append(t)
    tb=from_benchmark()
    openings=Counter();after_think=Counter();think_token=tok.convert_tokens_to_ids('<think>')
    rank_rows=sorted(range(len(byrow)),key=lambda x:digest('blind-read',x))
    sample_set=set(rank_rows[:96]);blind=[];pairs=[];counts=Counter();parsed=Counter();profiles=Counter();hist=[]
    idx=0
    for entry in get(run_path('assets')/'result.json')['dataset_files']:
        path=ROOT/entry['path'];assert sha(path)==entry['sha256']
        for batch in pq.ParquetFile(path).iter_batches(batch_size=8,columns=['conversations']):
            for ms in batch.column(0).to_pylist():
                rowids=arrow['ids'][idx].as_py();turns=byrow[idx]
                parts=[rowids[t['start']:t['end']] for t in turns]
                raw=tok.batch_decode(parts,skip_special_tokens=False,clean_up_tokenization_spaces=False)
                retok=tok(raw,add_special_tokens=False,return_offsets_mapping=True)
                tmp=[];cand=[];row_tot=np.zeros(5,dtype=np.int64)
                for j,(t,x) in enumerate(zip(turns,raw)):
                    i=t['message_index'];counts['turns']+=1;counts['target_tokens']+=len(parts[j])
                    first=parts[j][:2];openings[tuple(first)]+=1
                    if think_token in parts[j][:6]:
                        pos=parts[j][:6].index(think_token)+1
                        if pos<len(parts[j]):after_think[parts[j][pos]]+=1
                    if list(retok['input_ids'][j])!=parts[j]:
                        counts['unaligned_turns']+=1;counts['unaligned_tokens']+=len(parts[j]);continue
                    lab,spans,obj=token_labels(x,retok['offset_mapping'][j])
                    bins=np.bincount(lab,minlength=5);row_tot+=bins
                    counts['turns_with_tagged_thought']+=int(bins[1]>0);counts['recognized_action_turns']+=int(obj is not None)
                    if bins[1]:hist.append(float(bins[1]/len(lab)))
                    for k,n in zip(CLASSES,bins):parsed[k]+=int(n)
                    if t['encoding']!='qwen3_nothink' or t['end']<=0 or t['end']>15000 or len(parts[j])>1800:continue
                    if idx in sample_set and len(parts[j])>=24:
                        cand.append((digest('one-turn',idx,i),t,{k:int(n) for k,n in zip(CLASSES,bins)}))
                    if i<2 or ms[i-1]['role']!='user' or ms[i-2]['role']!='assistant':continue
                    obs=observation(ms[i-1]['content'])
                    if not obs:continue
                    tmp.append({'i':i,'turn':t['index'],'cmd':commands(ms[i-2]['content']),
                                'target':ms[i]['content'],'prefix':lambda i=i:ms[:i],'header':obs[0],'body':obs[1],'file':entry['path']})
                if cand:
                    _,t,bins=min(cand,key=lambda v:v[0]);i=t['message_index']
                    blind.append({'row':idx,'turn':t['index'],'i':i,'prefix':ms[:i],'target':ms[i]['content'],'known_tokens':bins,
                                   'evidence_hash':digest(ms[:i+1]),'sample_order':digest('blind-read',idx)})
                pp=eligible_pairs(tmp,idx,'training')
                if pp:pairs.append(pp);profiles[pp['command_type']]+=1
                idx+=1
                if idx%300==0:progress(D.name,idx,len(byrow),'count_and_select')
    assert idx==9437 and counts['turns']==205393 and counts['target_tokens']==79642069
    assert sum(parsed.values())+counts['unaligned_tokens']==counts['target_tokens']
    blind.sort(key=lambda x:x['sample_order'])
    select=blind[:48];put(E/'blind-turns.json',select)
    put(D/'manual-sample.json',[{'row':q['row'],'turn':q['turn'],'target':q['target'],'known_tokens':q['known_tokens'],
        'previous':q['prefix'][-1]['content'][:2000],'evidence_hash':q['evidence_hash']} for q in select[:16]])
    train=best_pairs(pairs,48);extension=best_pairs(tb,24)
    put(D/'opening-patterns.json',{'all_turns':counts['turns'],'first_two':[{'ids':list(k),'text':tok.decode(list(k)),'turns':v} for k,v in openings.most_common(60)],'turns_with_opening_think':sum(after_think.values()),'after_opening_think':[{'id':k,'text':tok.decode([k]),'turns':v} for k,v in after_think.most_common(55)]})
    put(E/'pairs.json',{'training':train,'benchmark':extension,'all_source_eligibility':{'training':len(pairs),'benchmark':len(tb),'command_types':dict(profiles)},
                         'rule':'Identical literal command sequence and feedback header; different genuine output (at least 3 distinct tokens and Jaccard <=0.95), length within 4x, different next command. Distinct source groups.'})
    data={'metrics':{**dict(counts),**{k+'_tokens':v for k,v in parsed.items()},'sampled_source_rows':len(select),'paired_training_sources':len(train),'paired_benchmark_sources':len(extension)},
          'token_share_all':{k:v/counts['target_tokens'] for k,v in parsed.items()},'per_tagged_turn_thought_share_quantiles':np.quantile(hist,[.1,.5,.9]).tolist() if hist else [],
          'segmentation':'Actual frozen training target IDs. Token midpoint (Unicode); thought = text between leading tags, analysis/plan/command are the actual recognized JSON string interiors. Other includes tags, structure and unrecognized text. Unaligned IDs counted separately.'}
    progress(D.name,idx,idx,'complete');finish(D.name,data)
    progress(E.name,len(train)+len(extension),len(train)+len(extension),'observation_pairs_frozen')
    state(E.name,'planned','waiting_for_model_comparison')
    print(data,flush=True);print('pairs',len(train),len(extension),dict(profiles),flush=True)
if __name__=='__main__':main()

