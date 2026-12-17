"""Find observed parser rejections rescued by punctuation edits before an unchanged final action."""
from collections import Counter,defaultdict
import hashlib
import importlib.util
import itertools
import json
import re
import sys
from behavior_scale_build_plan import family_contrasts,target_render
from behavior_scale_format import PARSER_SHA,REV,context_hash
from common import ROOT,finish,get,now,put,run_path,sha,state

SCREEN=run_path('behavior-scale-brace-screen')
ATTR=run_path('behavior-scale-brace-attribution')
SAMPLE=run_path('behavior-scale-sampling')
ROLL=run_path('tbv2-completion-rollouts')
OPEN=re.compile(r'\{\s*"(?:analysis|plan|commands|task_complete)"\s*:')
END=re.compile(r'\s*(?:\x60{3}\s*)?\Z')
BRACE={'{':'(', '}':')'}


def parser():
    src=SCREEN/'pinned_parser.py'
    if sha(src)!=PARSER_SHA:raise ValueError('Different Harbor parser source')
    spec=importlib.util.spec_from_file_location('brace_pinned_parser',src)
    module=importlib.util.module_from_spec(spec)
    sys.modules[spec.name]=module
    spec.loader.exec_module(module)
    return module.TerminusJSONPlainParser()


def altered(text,positions):
    chars=list(text)
    for i in positions:chars[i]=BRACE[chars[i]]
    return ''.join(chars)


def rescue(p,text):
    rejected=p.parse_response(text)
    if not rejected.error:return 'accepted',None
    first,_=p._extract_json_content(text)
    if not first:return 'no_first_balanced_fragment',None
    dec=json.JSONDecoder()
    for match in OPEN.finditer(text):
        a=match.start()
        try:obj,b=dec.raw_decode(text,a)
        except ValueError:continue
        if not isinstance(obj,dict) or not {'analysis','plan','commands'}<=obj.keys() or not END.fullmatch(text[b:]):
            continue
        action=text[a:b]
        intended=p.parse_response(action)
        if intended.error:continue
        if text.find(first,0,a)<0:return 'parser_fragment_not_wholly_before_final_action',None

        def accepted(points):
            patched=altered(text,points)
            selected,_=p._extract_json_content(patched)
            if selected!=action:return False
            recovered=p.parse_response(patched)
            return (not recovered.error and recovered.commands==intended.commands
                    and recovered.is_task_complete==intended.is_task_complete
                    and recovered.plan==intended.plan and recovered.analysis==intended.analysis)

        points=set()
        for _ in range(8):
            if accepted(points):break
            changed=altered(text,points)
            wrong,_=p._extract_json_content(changed)
            loc=changed.find(wrong,0,a) if wrong else -1
            if loc<0:break
            add={loc+j for j,c in enumerate(wrong) if c in BRACE}
            if not add-points:break
            points.update(add)
            if len(points)>12:break
        if len(points)>12 or not accepted(points):
            return 'brace_only_edit_not_sufficient_within_search_budget',None
        minimal='inclusion-minimal in selected leading fragments'
        if len(points)<=8:
            for size in range(1,len(points)+1):
                valid=next((set(c) for c in itertools.combinations(sorted(points),size) if accepted(c)),None)
                if valid:
                    points=valid
                    break
            minimal='fewest substitutions among braces in selected leading fragments'
        else:
            for i in sorted(points):
                if accepted(points-{i}):points.remove(i)
        patched=altered(text,points)
        assert patched[a:]==text[a:] and accepted(points)
        return 'verified_brace_capture',{'error':rejected.error,'first_selected':first[:240],
          'first_sha256':hashlib.sha256(first.encode()).hexdigest(),'action_start':a,'action_end':b,
          'action_sha256':hashlib.sha256(action.encode()).hexdigest(),
          'edits':[{'i':i,'old':text[i],'new':patched[i]} for i in sorted(points)],'minimality':minimal,
          'repaired_warning':p.parse_response(patched).warning,'action_commands':len(intended.commands)}
    return 'no_independently_valid_terminal_action',None


def inputs():
    for r in get(ROLL/'result.json')['trials']:
        if not r.get('probe_calls'):continue
        for f in sorted((ROOT/r['probe_calls']).glob('call-*.json')):
            d=get(f);c=d['response']['choices'][0]
            yield 'original',f,r['task'],d['request']['messages'],c['message'],c['finish_reason'],d['request'].get('seed'),None
    assert (SAMPLE/'complete.json').exists()
    requests={}
    for rec in get(SAMPLE/'result.json')['samples']:
        f=ROOT/rec['artifact'];d=get(f);m=d['metadata']
        assert m==rec
        src=m['request_path']
        if src not in requests:
            assert sha(ROOT/src)==m['request_sha256']
            requests[src]=get(ROOT/src)['request']['messages']
        yield 'resampled',f,m['task'],requests[src],d['message'],m['finish_reason'],m['seed'],m['prompt_ids_sha256']


def make_plan(cases):
    by_task=defaultdict(lambda:defaultdict(list))
    for r in cases:by_task[r['task']][r['context_id']].append(r)
    chosen=[]
    for task,contexts in sorted(by_task.items()):
        ordered=[sorted(v,key=lambda e:(e['kind'],e['source'])) for k,v in sorted(contexts.items())]
        selected=[v[j] for j in range(2) for v in ordered if len(v)>j]
        chosen.extend(selected[:4])
    pairs=[];queries=[];episodes=[]
    for r in chosen[:24]:
        d=get(ROOT/r['source'])
        if r['kind']=='original':
            msg=d['response']['choices'][0]['message'];history=d['request']['messages']
        else:
            msg=d['message'];history=get(ROOT/d['metadata']['request_path'])['request']['messages']
        raw=msg['content'];proof=r['proof']
        bad,spans,meta=target_render(msg)
        def coord(i):
            return i+(meta['inserted_chars'] if i>=meta['insertion_position'] else 0)
        points=[coord(e['i']) for e in proof['edits']]
        good=altered(bad,points)
        start=coord(proof['action_start']);end=coord(proof['action_end']-1)+1
        assert good[start:end]==bad[start:end]==raw[proof['action_start']:proof['action_end']]
        cut={**spans,'format_local':[[i,i+1] for i in points],'action_local':[[start,end]]}
        for suffix,target in [('bad',bad),('minimal-edit',good)]:
            rid=r['id']+'-'+suffix;repeat=len(queries)+1
            queries.append({'id':rid,'repeat':repeat,'source':r['source'],'task':r['task'],
                'message_index':len(history),'target_char_spans':cut,'role':suffix,
                'render':meta,'context_id':r['context_id'],'source_sha256':r['source_sha256']})
            episodes.append({'repeat':repeat,'source':r['source'],'source_sha256':r['source_sha256'],
                'conversations':[*[{'role':m['role'],'content':m['content']} for m in history],{'role':'assistant','content':target}]})
        pairs.append({'id':r['id'],'context_id':r['context_id'],'task':r['task'],'half':'cross_parity',
                      'positive':r['id']+'-bad','negative':r['id']+'-minimal-edit','source':r['source']})
    nctx=len({r['context_id'] for r in pairs});ntask=len({r['task'] for r in pairs})
    eligible=nctx>=4 and ntask>=2
    if eligible:
        contrasts,design=family_contrasts('brace_capture',pairs)
        f=ATTR/'query-input-episodes.json'
        put(f,{'episodes':episodes})
        put(ATTR/'query-plan.json',{'status':'frozen_before_ranking','selected_at':now(),
            'episodes_path':str(f.relative_to(ROOT)),'episodes_sha256':sha(f),'queries':queries,
            'pairs':pairs,'contrasts':contrasts,'design':design,'parser_sha256':PARSER_SHA,
            'control':'Observed hard rejection minus controlled explanation-brace edit, identical intended JSON bytes/action'})
    return {'selected_pairs':len(pairs),'selected_contexts':nctx,'selected_tasks':ntask,'h200_eligible':int(eligible)}


def main():
    state(SCREEN.name,'running','scan_recorded_visible_outputs')
    p=parser();counts=defaultdict(Counter);cases=[];by_task=defaultdict(Counter)
    for kind,f,task,msgs,m,stop,seed,pids in inputs():
        text=m.get('content')
        if stop!='stop':label='truncated_or_other_finish'
        elif not text or text=='None':label='no_visible_content'
        else:
            label,res=rescue(p,text)
            if res:
                cases.append({'id':f'c{len(cases):04d}','kind':kind,'source':str(f.relative_to(ROOT)),
                  'source_sha256':sha(f),'task':task,'context_id':context_hash(msgs),
                  'prompt_ids_sha256':pids,'seed':seed,'proof':res})
        counts[kind][label]+=1;by_task[task][label]+=1
    put(SCREEN/'natural-cases.json',{'parser_sha256':PARSER_SHA,'revision':REV,'counts':counts,'by_task':by_task,'cases':cases})
    stats=make_plan(cases)
    finish(SCREEN.name,{'metrics':{'responses_scanned':sum(sum(v.values()) for v in counts.values()),
          'original_calls':sum(counts['original'].values()),'resamples':sum(counts['resampled'].values()),
          'observed_brace_capture':len(cases),'observed_contexts':len({r['context_id'] for r in cases}),
          'tasks':len({r['task'] for r in cases}),**stats},'raw':'natural-cases.json','counts':counts})
    print(get(SCREEN/'result.json')['metrics'],flush=True)


if __name__=='__main__':main()
