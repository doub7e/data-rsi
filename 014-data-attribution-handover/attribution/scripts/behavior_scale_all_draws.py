"""Compare all available draws against the paired panel and resample disjoint class means."""
from collections import defaultdict
import json
import os
from pathlib import Path
import random
from behavior_native_tokens import native_token_pair
from behavior_scale_build_plan import load_inputs,target_render
from common import ROOT,get,now,put,run_path,sha

S=run_path(os.environ.get('BEHAVIOR_REPLAY_SAMPLING_RUN','behavior-scale-sampling'))
D=run_path(os.environ.get('BEHAVIOR_REPLAY_ATTRIBUTION_RUN','behavior-scale-all-draws-attribution'))
OLD=run_path('behavior-scale-format-attribution')
FAMILIES=('hard_rejection','warning_vs_strict','python_heredoc','heredoc_vs_inline')


def weights(groups):
    counts=defaultdict(list)
    for c,g in groups.items():counts[g['task']].append(g)
    out={}
    for gg in counts.values():
        for g in gg:
            for key,sign in [('positive',1),('negative',-1)]:
                for q in g[key]:
                    out[q]=sign/(len(counts)*len(gg)*len(g[key]))
    return out


def make_plan(native=True):
    if (D/'query-plan.json').exists():
        raise FileExistsError(f'Use a new attribution run directory: {D}')
    contexts,src,inventory,hashes,counts=load_inputs(S)
    families={};contrasts=[];used=set()
    for f in ('hard_rejection',) if native else FAMILIES:
        groups={}
        for cid,rows in inventory.items():
            def group(row):
                if f!='heredoc_vs_inline':return row['classes'].get(f)
                return {'heredoc':'positive','python_c':'negative'}.get(row['python_style'])
            pos=[r['id'] for r in rows if group(r)=='positive']
            neg=[r['id'] for r in rows if group(r)=='negative']
            if pos and neg:
                groups[cid]={'task':rows[0]['task'],'positive':pos,'negative':neg}
                used.update([*pos,*neg])
        if not groups:continue
        tasks=sorted({g['task'] for g in groups.values()});stats={'contexts':groups,'tasks':tasks}
        families[f]=stats
        def add(label,participants):
            contrasts.append({'id':f+'__'+label,'weights':weights(participants),
                              'tasks':sorted({g['task'] for g in participants.values()})})
        add('mean',groups)
        if len(tasks)>=3:
            for t in tasks:add('loo_'+t,{k:v for k,v in groups.items() if v['task']!=t})
        if len(tasks)>=4:
            tt=tasks[:];random.Random(42).shuffle(tt)
            for name,ls in [('task_half_a',tt[:len(tt)//2]),('task_half_b',tt[len(tt)//2:])]:
                add(name,{k:v for k,v in groups.items() if v['task'] in ls})
    pool={r['id']:r for rr in inventory.values() for r in rr}
    qs=[];eps=[]
    for i,k in enumerate(sorted(used)):
        r=pool[k];ctx=r['context_id']
        if native:
            native_token_pair(get(ROOT/r['source']).get('native'), r['source'])
            target=r['message'].get('content') or ''
            spans={}
            render={'mode':'actual_api_token_ids','viewer':'API content only'}
        else:
            target,spans,render=target_render(r['message'])
        pre=[{'role':m['role'],'content':m['content']} for m in src[ctx]]
        q={'id':k,'repeat':i,'task':r['task'],'source':r['source'],'source_sha256':hashes[k],
           'context_id':ctx,'target_char_spans':spans,'message_index':len(pre),'step_id':None,
           'verifier_reward':int(r['parser_outcome']=='recovered'),'rendering':render}
        e={'repeat':i,'source':r['source'],'source_sha256':hashes[k],'reward':q['verifier_reward'],
           'conversations':pre+[{'role':'assistant','content':target}],
           'assistant_messages':[{'message_index':len(pre),'step_id':None,'copied_context':False}]}
        qs.append(q);eps.append(e)
    p=D/'query-input-episodes.json';put(p,{'episodes':eps})
    put(D/'query-plan.json',{'status':'frozen_before_all_draw_scores','selected_at':now(),
        'episodes_path':str(p.relative_to(ROOT)),'episodes_sha256':sha(p),'queries':qs,
        'contrasts':contrasts,'families':families,'sample_counts':counts,
        'query_token_source':'vllm' if native else 'legacy_rendered_text',
        'normalization':'All eligible draws, equal class mass per context, equal contexts within task, equal tasks.'})


def seed_cache():
    from behavior_scale_h200 import tokenise,SCOPES
    plan=get(D/'query-plan.json')
    new=tokenise(plan);old=get(OLD/'query-tokens.json')['queries']
    where={r['id']:(i,r) for i,r in enumerate(old)}
    cache=D/'elementary';cache.mkdir(exist_ok=True)
    proof=get(OLD/'query-runtime.json')
    assert proof['identity']['profile_id']=='turn-h200'
    dig,tok=sha(D/'query-plan.json'),sha(D/'query-tokens.json')
    reused=0
    for i,row in enumerate(new):
        if row['id'] not in where:continue
        j,ref=where[row['id']]
        assert row['ids']==ref['ids'] and all(row['scopes'][s]==ref['scopes'][s] for s in SCOPES)
        source=OLD/'elementary'/f'q{j:04d}.safetensors'
        mark=get(source.with_suffix('.json'));assert sha(source)==mark['sha256']
        path=cache/f'q{i:04d}.safetensors'
        if not path.exists():os.link(source,path)
        assert sha(path)==mark['sha256']
        put(path.with_suffix('.json'),{**mark,'query_plan_sha256':dig,'token_file_sha256':tok,
                                       'reused_from':str(source.relative_to(ROOT))})
        reused+=1
    put(D/'cache-reuse.json',{'copied_identical_h200_vectors':reused,'total':len(new)})
    print('REUSED',reused,'OF',len(new),flush=True)


def curves():
    import numpy as np
    p=get(D/'query-plan.json')
    a=np.load(D/'elementary-gram.npz',allow_pickle=False);idx={k:i for i,k in enumerate(a['query_ids'].tolist())}
    res={}
    for f,info in p['families'].items():
        contexts=info['contexts']
        for max_m in [1,2,3,4]:
            cohort={k:v for k,v in contexts.items() if min(len(v[c]) for c in ('positive','negative'))>=2*max_m}
            tasks=sorted({v['task'] for v in cohort.values()})
            if not cohort:continue
            task_ct={t:sum(v['task']==t for v in cohort.values()) for t in tasks}
            for m in range(1,max_m+1):
                rng=random.Random(29017+m)
                va=[];vb=[]
                for _ in range(200):
                    sides=np.zeros((2,len(idx)))
                    for ctx in cohort.values():
                        for cls,sign in [('positive',1),('negative',-1)]:
                            sel=rng.sample(ctx[cls],m*2)
                            w=sign/(len(tasks)*task_ct[ctx['task']]*m)
                            for j in range(2):sides[j,[idx[k] for k in sel[j*m:(j+1)*m]]]+=w
                    va.append(sides[0]);vb.append(sides[1])
                va=np.stack(va);vb=np.stack(vb)
                for scope in a.files:
                    if scope=='query_ids':continue
                    g=a[scope];x=va@g;y=vb@g
                    cs=(x*vb).sum(1)/np.sqrt(np.maximum(1.e-100,(x*va).sum(1)*(y*vb).sum(1)))
                    res[f'{f}/{scope}/panel{max_m}/draws{m}']={'tasks':tasks,'contexts':sorted(cohort),'m':m,'max_m':max_m,
                        'median':float(np.median(cs)),'p10':float(np.quantile(cs,.1)),'p90':float(np.quantile(cs,.9))}
    put(D/'sample-size-curves.json',{'curves':res,'repeats':200,'definition':'Each half uses m independent actions per class per context; no draw appears in both halves. Compare m within a fixed panel.'})


if __name__=='__main__':
    import sys
    if sys.argv[1] in ('plan','plan-legacy'):make_plan(native=sys.argv[1]=='plan')
    elif sys.argv[1]=='cache':seed_cache()
    elif sys.argv[1]=='curves':curves()
    else:raise ValueError(sys.argv[1])
