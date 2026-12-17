"""Freeze literal-equivalent one-command Python shell forms. Does not run sampled code."""
from collections import defaultdict
from copy import deepcopy
import ast
import hashlib
import difflib
import json
import re
import shlex

from behavior_scale_build_plan import target_render, family_contrasts
from behavior_scale_format import load_parser
from common import CONFIG,ROOT,get,now,put,run_path,state,sha

S=run_path('behavior-scale-sampling')
D=run_path('behavior-scale-equivalent-attribution')
HERE=re.compile(r"""^\s*(python(?:3(?:\.\d+)?)?)\s+(?:-\s+)?<<\s*(['"])([A-Za-z_]\w*)\2\s*\n(.*)\n\3\s*$""",re.S)
STR=re.compile(r'"keystrokes"\s*:\s*("(?:\\.|[^"\\])*")')
# Exclude scripts that intentionally depend on invocation type or shell expansion.
ENV_DEP=re.compile(r'\b(__file__|argv|stdin|sys\.path|input\s*\(|inspect\.stack|multiprocessing)\b')

def equivalent(command):
    text=command.strip()
    if not text or ENV_DEP.search(text):return None
    h=HERE.fullmatch(text)
    if h:
        exe,_,delimiter,body=h.groups()
        body=body.rstrip('\n')+'\n'
        new=exe+' -c '+shlex.quote(body)+'\n'
        assert shlex.split(new)==[exe,'-c',body]
        orig='heredoc'
    else:
        if not re.match(r'^python(?:3(?:\.\d+)?)?\s+-c\s+[\x27"]',text) or any(c in text for c in ('`','$','\\\n')):return None
        try: args=shlex.split(text)
        except ValueError:return None
        if len(args)!=3 or args[1]!='-c':return None
        exe,_,body=args
        delimiter='PY'
        if delimiter in body.splitlines():return None
        new=exe+" <<'"+delimiter+"'\n"+body.rstrip('\n')+'\n'+delimiter+'\n'
        orig='inline'
    if len(body)<30 or len(body)>6000:return None
    try:
        tree=ast.parse(body)
        if not tree.body:return None
        assert ast.dump(tree)==ast.dump(ast.parse(body.rstrip('\n')+'\n'))
    except (ValueError,SyntaxError):return None
    return orig,new,body


def prepare():
    # Freeze sample rule before using any index rankings here.
    plan=get(S/'frozen-contexts.json')
    ctx={x['id']:x for x in plan['contexts']}
    bytask=defaultdict(list)
    def sources():
        for f in sorted((S/'samples').glob('*/*.json')):
            data=get(f);meta=data['metadata']
            yield f,meta['task'],meta['context'],ctx[meta['context']],data['message'],meta['finish_reason']
        root=run_path('tbv2-completion-rollouts')
        for trial in get(root/'result.json')['trials']:
            directory=trial.get('probe_calls')
            if not directory:continue
            for f in sorted((ROOT/directory).glob('call-*.json')):
                data=get(f)
                resp=data['response']['choices'][0]
                spec={'request_path':str(f.relative_to(ROOT))}
                yield f,trial['task'],trial['id']+'-'+f.stem,spec,resp['message'],resp.get('finish_reason')
    for f,task,context,sr,m,finish_reason in sources():
        if finish_reason!='stop':continue
        text=m.get('content') or ''
        for match in STR.finditer(text):
            try:
                command=json.loads(match[1])
            except ValueError:
                continue
            transform=equivalent(command) if isinstance(command,str) else None
            if not transform:continue
            orig,new,body=transform
            if len(STR.findall(text))!=1:continue
            # Confirm the documented action JSON contains this literal as its unique command.
            valid=False
            for start in re.finditer(r'\{',text):
                try:
                    obj,_=json.JSONDecoder().raw_decode(text[start.start():])
                except ValueError:continue
                if isinstance(obj,dict) and isinstance(obj.get('commands'),list) and len(obj['commands'])==1:
                    item=obj['commands'][0]
                    if isinstance(item,dict) and item.get('keystrokes')==command:
                        valid=True;break
            if not valid:continue
            alt=deepcopy(m)
            alt['content']=text[:match.start(1)]+json.dumps(new,ensure_ascii=False)+text[match.end(1):]
            # Exclude explicit format claims in prose shared by both targets.
            desc=((m.get('reasoning') or m.get('reasoning_content') or '')+' '+str(obj.get('analysis',''))+' '+str(obj.get('plan',''))).lower()
            if any(s in desc for s in ('heredoc','here-doc','inline python','python -c','python3 -c')):continue
            bytask[task].append((context,orig,sha(f),f,m,alt,sr,body))
            break
    selected=[]
    for task,rows in sorted(bytask.items()):
        # Prefer diverse prompts and both naturally emitted forms; never use the score.
        seen=set();forms=set();keep=[]
        while rows and len(keep)<4:
            j=min(range(len(rows)),key=lambda j:(rows[j][0] in seen, rows[j][1] in forms,rows[j][2]))
            v=rows.pop(j);keep.append(v);seen.add(v[0]);forms.add(v[1])
        selected.extend((task,v) for v in keep)
    qs=[];eps=[];pairs=[]
    for task,(context,orig,source_sha,path,m,alt,spec,body) in selected:
        prompt=get(ROOT/spec['request_path'])['request']['messages']
        prefix=[{'role':x['role'],'content':x['content']} for x in prompt]
        key=task+'-'+source_sha[:10]
        pair={'context_id':context,'task':task,'half':'even' if sum(p['context_id']==context for p in pairs)%2==0 else 'odd',
              'equivalence':'identical Python AST and program under the specified invocation restrictions',
              'python_body_sha256':hashlib.sha256(body.encode()).hexdigest()}
        for label,msg in [(orig,m),('inline' if orig=='heredoc' else 'heredoc',alt)]:
            target,ranges,render=target_render(msg)
            qid=key+'-'+label
            q={'id':qid,'repeat':len(qs)+1,'task':task,'context_id':context,'source':str(path.relative_to(ROOT)),
               'message_index':len(prefix),'step_id':None,'verifier_reward':int(label=='heredoc'),
               'target_char_spans':ranges,'rendering':render,'source_sha256':source_sha,
               'judgment':label,'controlled_edit':label!=orig}
            qs.append(q)
            eps.append({'repeat':q['repeat'],'source':q['source'],'source_sha256':source_sha,
                        'reward':q['verifier_reward'],'conversations':prefix+[{'role':'assistant','content':target}],
                        'assistant_messages':[{'message_index':len(prefix),'step_id':None,'copied_context':False}]})
            pair['positive' if label=='heredoc' else 'negative']=qid
        # Inspect exactly the same internal text in the two Python bodies,
        # and separately the differing invocation syntax.
        cmd_matches=[]
        for ep in eps[-2:]:
            raw=ep['conversations'][-1]['content']
            matches=[v for v in STR.finditer(raw) if re.match(r'\s*python(?:3(?:\.\d+)?)?\s',json.loads(v[1]))]
            if len(matches)!=1:
                matches=matches[-1:]
            assert matches
            cmd_matches.append(matches[0])
        a,b=cmd_matches
        shared=difflib.SequenceMatcher(None,a[1],b[1],autojunk=False).find_longest_match()
        assert shared.size>6
        width=min(96,shared.size-2); gap=(shared.size-width)//2
        for q,hit,idx in zip(qs[-2:],cmd_matches,(shared.a,shared.b)):
            marker=re.search(r'python(?:3(?:\.\d+)?)?\s+(?:-c|(?:-\s+)?<<-?)', hit[1])
            assert marker
            q['target_char_spans']['shell_marker']=[[hit.start(1)+marker.start(),hit.start(1)+marker.end()]]
            start=hit.start(1)+idx+gap
            q['target_char_spans']['program_literal']=[[start,start+width]]
        pairs.append(pair)
    if not pairs:raise ValueError('No equivalence pairs')
    contrasts,coverage=family_contrasts('equivalent_python',pairs)
    ep=D/'query-input-episodes.json'
    put(ep,{'episodes':eps})
    put(D/'query-plan.json',{'selected_at':now(),'status':'frozen_before_ranking','episodes_path':str(ep.relative_to(ROOT)),
        'episodes_sha256':sha(ep),'queries':qs,'contrasts':contrasts,'families':{'equivalent_python':{**coverage,'pairs':pairs}},
        'note':'One observed and one controlled surface rendering per pair. Equal-task weighting. Half label is independent Python source within a context, not two generated variants of that source.'})
    return len(qs),coverage


if __name__=='__main__':
    if not (D/'query-plan.json').exists():print(prepare())
