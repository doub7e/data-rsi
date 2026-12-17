"""Freeze three task-balanced, same-history attribution comparisons after sampling."""
import argparse
import collections
import hashlib
import json
import os
import random
import re
from pathlib import Path

from behavior_scale_format import PARSER_SHA, classify_response, context_hash, load_parser
from common import ROOT, get, now, put, run_path, sha

FAMILIES = ('hard_rejection', 'warning_vs_strict', 'python_heredoc')
SHELL_PY = re.compile(r'(?:^|&&\s*|;\s*)(?:/[\w./-]+/)?python(?:3(?:\.\d+)?)?(?=\s|$)')
HERE = re.compile(r'^\s+(?:(?:-u|-B|-I|-)\s+)*<<-?\s*(?:[\w\'-]|")')
INLINE = re.compile(r'^\s+(?:(?:-u|-B|-I)\s+)*-c(?:\s|$)')
JSON_FIELD = re.compile(r'"(?:analysis|plan|commands|keystrokes|task_complete)"\s*:')
SEED = 42


def clean_string(value):
    return value if isinstance(value, str) and value.strip() not in ('', 'None', 'null') else ''


def merge_ranges(intervals):
    out = []
    for a, b in sorted(intervals):
        if a >= b:
            continue
        if out and a <= out[-1][1]:
            out[-1][1] = max(out[-1][1],b)
        else:
            out.append([a,b])
    return out


def target_render(message):
    """Retain both channels; map original content coordinates through any insertion."""
    content = clean_string(message.get('content'))
    reason = clean_string(message.get('reasoning_content')) or clean_string(message.get('reasoning'))
    if not content:
        raise ValueError('A query requires visible output.')
    stripped_reason = reason.strip()
    leading = re.match(r'^\s*<think>\s*',content)
    pivot = 0
    inserted = ''
    shared = 0
    if not reason:
        mode = 'raw_content_only'
    elif stripped_reason in content:
        mode = 'structured_reasoning_already_present'
    elif leading:
        after_tag = leading.end()
        common = os.path.commonprefix([content[after_tag:],stripped_reason])
        pivot = after_tag + len(common)
        shared = len(common)
        # Keep the shared prefix in its original position. Insert only the
        # additional reasoning-channel suffix, then resume the raw content.
        inserted = stripped_reason[shared:] + '\n'
        mode = 'merge_into_content_think_tag'
    else:
        stripped_content = content.lstrip()
        common = os.path.commonprefix([stripped_content,stripped_reason])
        if len(common) >= 32:
            shared = len(common)
            pivot = len(content)-len(stripped_content)+shared
            inserted = stripped_reason[shared:]+'\n'
            mode='merge_shared_untagged_prefix'
        else:
            inserted = '<think>\n'+reason+'\n</think>\n\n'
            mode='prepend_separate_reasoning'
    target = content[:pivot]+inserted+content[pivot:]
    left = len(inserted)
    def map_spans(intervals):
        mapped = []
        for a,b in intervals:
            if a<pivot:
                mapped.append((a,min(b,pivot)))
            if b>pivot:
                mapped.append((max(a,pivot)+left,b+left))
        return merge_ranges(mapped)

    first_key = JSON_FIELD.search(content)
    first_brace = content.rfind('{', 0, first_key.start()) if first_key else -1
    anchor = max(0,first_brace)
    # Identical rule for every class, including malformed JSON: the visible
    # surface prefix/suffix and the opening of the candidate action object.
    format_windows = [(0,min(64,len(content))),(anchor,min(anchor+96,len(content))),
                      (max(0,len(content)-64),len(content))]
    keys = list(re.finditer(r'"keystrokes"\s*:\s*"',content))
    action_windows = [(m.start(),min(m.end()+128,len(content))) for m in keys[:3]]
    spans={'visible_content':map_spans([(0,len(content))]),
           'format_local':map_spans(format_windows),
           'action_local':map_spans(action_windows or format_windows),
           'terminal_window':map_spans([(max(0,len(content)-256),len(content))])}
    return target,spans,{'mode':mode,'raw_content_chars':len(content),
        'separate_reasoning_chars':len(reason),'shared_leading_chars':shared,
        'insertion_position':pivot,'inserted_chars':left,
        'offset_unit':'Python Unicode code points; start inclusive, end exclusive'}


def python_style(commands):
    """Label executable Python invocations on the leading shell command line."""
    styles=set()
    for command in commands:
        lines=command.keystrokes.strip().splitlines()
        if not lines:
            continue
        line=lines[0].strip()
        if line in ('C-c','C-d','C-m','C-l'):
            continue
        match=SHELL_PY.search(line)
        if not match:
            styles.add('other')
        elif HERE.match(line[match.end():]):
            styles.add('heredoc')
        elif INLINE.match(line[match.end():]):
            styles.add('python_c')
        else:
            styles.add('other_python')
    return next((s for s in ('heredoc','python_c','other_python','other') if s in styles),None)


def load_inputs(sampling, permit_partial=False):
    frozen=get(sampling/'frozen-contexts.json')['contexts']
    contexts={c['id']:c for c in frozen}
    srcs={}
    parser=load_parser()
    inventory=collections.defaultdict(list)
    label_counts=collections.Counter()
    file_hashes={}
    records=[]
    for p in sorted((sampling/'samples').glob('*/*.json')):
        sample=get(p)
        m=sample['metadata']
        ctx=contexts[m['context']]
        assert p.parent.name==ctx['id'] and m['task']==ctx['task']
        assert m['request_path']==ctx['request_path'] and m['request_sha256']==ctx['request_sha256']
        if ctx['id'] not in srcs:
            source=(ROOT/ctx['request_path']).resolve()
            source.relative_to(ROOT)
            assert sha(source)==ctx['request_sha256']
            srcs[ctx['id']]=get(source)['request']['messages']
            assert context_hash(srcs[ctx['id']])==ctx['messages_sha256']
        msg=sample['message']
        api={'choices':[{'finish_reason':m['finish_reason'],'message':msg}]}
        label=classify_response(parser,api)
        label_counts[label['outcome']]+=1
        content=clean_string(msg.get('content'))
        parsed=parser.parse_response(content) if label['outcome']=='recovered' and content else None
        style=python_style(parsed.commands) if parsed and not parsed.is_task_complete else None
        classes={}
        if content and label['outcome'] in ('recovered','repeated_rejection'):
            classes['hard_rejection']='positive' if label['outcome']=='repeated_rejection' else 'negative'
        if content and label['outcome']=='recovered':
            if label['warning']:
                classes['warning_vs_strict']='positive'
            elif label['strict_json_only']:
                classes['warning_vs_strict']='negative'
        if style:
            classes['python_heredoc']='positive' if style=='heredoc' else 'negative'
        rid=f"{ctx['id']}-s{m['repeat']:02d}"
        rec={'id':rid,'context_id':ctx['id'],'task':ctx['task'],'seed':m['seed'],'repeat':m['repeat'],
             'parity':m['seed']%2,'source':str(p.relative_to(ROOT)),'message':msg,
             'prompt_hash':m.get('prompt_ids_sha256'),'classes':classes,
             'python_style':style,'parser_outcome':label['outcome'],'parser_warning':label.get('warning'),
             'strict_json_only':label['strict_json_only']}
        inventory[ctx['id']].append(rec)
        file_hashes[rid]=sha(p)
        records.append(m)
    if not permit_partial:
        assert (sampling/'complete.json').is_file(),'Sampling has not completed'
        completed=get(sampling/'result.json')['samples']
        assert sorted(records,key=lambda m:(m['context'],m['repeat']))==sorted(completed,key=lambda m:(m['context'],m['repeat']))
        assert set(inventory)==set(contexts)
    for k,rr in inventory.items():
        assert len({r['id'] for r in rr})==len(rr)
        assert len({r['seed'] for r in rr})==len(rr)
        assert len({r['prompt_hash'] for r in rr})==1
    return contexts,srcs,inventory,file_hashes,dict(label_counts)


def select_pairs(family,inventory):
    pairs=[]
    for context,records in sorted(inventory.items()):
        def rank(row,side):
            style=row['python_style']
            tool_priority=(0 if style=='python_c' else 1 if style=='other_python' else 2)
            return (tool_priority if family=='python_heredoc' and side=='negative' else 0,row['seed'])
        def first(side,parity):
            choices=[r for r in records if r['classes'].get(family)==side
                     and (parity is None or r['parity']==parity)]
            return min(choices,key=lambda r:rank(r,side),default=None)
        found=[]
        for parity,name in ((0,'even'),(1,'odd')):
            a,b=first('positive',parity),first('negative',parity)
            if a and b:
                found.append((a,b,name))
        if not found:
            a,b=first('positive',None),first('negative',None)
            if a and b:
                found.append((a,b,'cross_parity'))
        for p,n,half in found:
            pairs.append({'context_id':context,'task':p['task'],'positive':p['id'],'negative':n['id'],
                          'half':half,'positive_seed':p['seed'],'negative_seed':n['seed'],
                          'positive_style':p['python_style'],'negative_style':n['python_style']})
    return pairs


def balanced_weights(pairs):
    by_task=collections.defaultdict(lambda:collections.defaultdict(list))
    for pair in pairs:
        by_task[pair['task']][pair['context_id']].append(pair)
    weights=collections.defaultdict(float)
    for contexts in by_task.values():
        for choices in contexts.values():
            weight=1/(len(by_task)*len(contexts)*len(choices))
            for p in choices:
                weights[p['positive']]+=weight
                weights[p['negative']]-=weight
    assert abs(sum(w for w in weights.values() if w>0)-1)<1e-8
    assert abs(sum(w for w in weights.values() if w<0)+1)<1e-8
    return dict(weights)


def family_contrasts(family,pairs):
    contrasts=[]
    tasks=sorted({p['task'] for p in pairs})
    def append(suffix,selected):
        contrasts.append({'id':family+'__'+suffix,'family':family,'subset':suffix,
             'weights':balanced_weights(selected),'tasks':sorted({p['task'] for p in selected}),
             'contexts':len({p['context_id'] for p in selected}),'pairs':len(selected)})
    if pairs:
        append('mean',pairs)
    dual={p['context_id'] for p in pairs if p['half']=='even'} & {p['context_id'] for p in pairs if p['half']=='odd'}
    matched=[p for p in pairs if p['context_id'] in dual]
    eligible_seed=len({p['task'] for p in matched})>=2
    if eligible_seed:
        for half in ('even','odd'):
            append('seed_'+half,[p for p in matched if p['half']==half])
    if len(tasks)>=4:
        shuffled=tasks.copy()
        random.Random(SEED).shuffle(shuffled)
        mid=len(shuffled)//2
        for suffix,subset in [('task_half_a',shuffled[:mid]),('task_half_b',shuffled[mid:])]:
            append(suffix,[p for p in pairs if p['task'] in subset])
    if len(tasks)>=3:
        for dropped in tasks:
            append('loo_'+dropped,[p for p in pairs if p['task']!=dropped])
    return contrasts,{'task_count':len(tasks),'context_count':len({p['context_id'] for p in pairs}),
                      'paired_contexts_in_both_seed_halves':len(dual),
                      'tasks_in_both_seed_halves':len({p['task'] for p in matched}),
                      'seed_half_eligible':eligible_seed,'task_half_eligible':len(tasks)>=4,
                      'loo_eligible':len(tasks)>=3}


def make_plan(sampling,output,preview=False):
    contexts,srcs,inventory,hashes,counts=load_inputs(sampling,permit_partial=preview)
    chosen=set()
    contrasts=[]
    families={}
    for family in FAMILIES:
        pairs=select_pairs(family,inventory)
        cons,coverage=family_contrasts(family,pairs)
        families[family]={'pairs':pairs,**coverage}
        contrasts+=cons
        for p in pairs:
            chosen.update([p['positive'],p['negative']])
    pool={r['id']:r for rr in inventory.values() for r in rr}
    queries,episodes,offsets=[],[],{}
    for repeat,key in enumerate(sorted(chosen),1):
        r=pool[key]
        prefix=[{'role':m['role'],'content':m['content']} for m in srcs[r['context_id']]]
        assert all(isinstance(m['content'],str) and m['role'] in ('user','assistant','system') for m in prefix)
        target,scopes,render=target_render(r['message'])
        q={'id':key,'repeat':repeat,'task':r['task'],'context_id':r['context_id'],'source':r['source'],
           'step_id':None,'message_index':len(prefix),'verifier_reward':int(r['parser_outcome']=='recovered'),
           'judgment':r['classes'],'reason':'Pinned Harbor parser evaluated raw sampled output',
           'target_char_spans':scopes,'rendering':render,'source_sha256':hashes[key]}
        e={'repeat':repeat,'source':r['source'],'source_sha256':hashes[key],'reward':q['verifier_reward'],
           'conversations':[*prefix,{'role':'assistant','content':target}],
           'assistant_messages':[{'message_index':len(prefix),'step_id':None,'copied_context':False}]}
        queries.append(q);episodes.append(e)
        offsets[key]=scopes
    if preview:
        return {'families':{k:{i:v for i,v in j.items() if i!='pairs'} for k,j in families.items()},
                'queries':len(queries),'contrasts':len(contrasts),'counts':counts}
    if not queries:
        raise RuntimeError('No available same-prefix contrasts. Inspect sample labels.')
    output.mkdir(parents=True,exist_ok=True)
    episode_path=output/'query-input-episodes.json'
    put(episode_path,{'episodes':episodes})
    put(output/'scope-spans.json',{'coordinate_system':'Unicode code point offsets in final assistant target, end exclusive',
                                  'queries':offsets})
    plan={'selected_at':now(),'status':'frozen_before_ranking','episodes_path':str(episode_path.relative_to(ROOT)),
          'episodes_sha256':sha(episode_path),'source_run':sampling.name,
          'source_result_sha256':sha(sampling/'result.json'),'frozen_contexts_sha256':sha(sampling/'frozen-contexts.json'),
          'parser_sha256':PARSER_SHA,'queries':queries,'families':families,'contrasts':contrasts,
          'score_sign':'Positive supports hard rejection, warning-bearing acceptance, or a Python heredoc relative to its matched comparison.',
          'selection':'Only independent new sampled responses. First eligible seed in each parity, at most two pairs per context/family. Cross-parity fallback only when neither parity has a pair. For tool comparisons prefer python -c then other Python.',
          'weighting':'Equal task weights, equal contexts within task, equal paired draws within context; each pair is positive minus negative.',
          'stability':'Seed halves use only the common set of contexts attainable on both disjoint parities and require at least two distinct matched tasks. Disjoint task halves require at least four tasks. LOO requires at least three tasks.',
          'sample_counts':counts,'scope_spans_file':str((output/'scope-spans.json').relative_to(ROOT))}
    put(output/'query-plan.json',plan)
    return {'queries':len(queries),'contrasts':len(contrasts),'pairs':{k:len(f['pairs']) for k,f in families.items()},
            'tasks':{k:f['task_count'] for k,f in families.items()}}


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--sampling-run',default='behavior-scale-sampling')
    parser.add_argument('--output-run',default='behavior-scale-format-attribution')
    parser.add_argument('--preview',action='store_true',help='Validate available samples and summarize; writes nothing')
    args=parser.parse_args()
    print(json.dumps(make_plan(run_path(args.sampling_run),run_path(args.output_run),args.preview),indent=2))
