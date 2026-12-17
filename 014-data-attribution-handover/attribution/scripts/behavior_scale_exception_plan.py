"""Freeze checked local exception response pairs for H200 attribution."""
from collections import Counter
import asyncio
import csv
import json
import re
from pathlib import Path

from behavior_scale_build_plan import target_render, merge_ranges, family_contrasts, select_pairs
from behavior_scale_format import PARSER_SHA, load_parser, context_hash
from common import ROOT,CONFIG,get,now,put,run_path,sha,state

SAMPLING=run_path('behavior-scale-exception-sampling')
DEST=run_path('behavior-scale-exception-attribution')
TASKS=run_path('tbv2-completion-rollouts')/'tasks'
FAMILY='ineffective_vs_local_recovery'


def matched_fragment(source, needles):
    for line in source.splitlines():
        if any(needle in line for needle in needles):
            return line.strip()
    return None


def judge(task,context,commands):
    code='\n'.join(c.keystrokes for c in commands)
    if task=='pandas-etl':
        breaking="re.search(r',\\s*(\\d+)$', row['address']).group(1)"
        fixing="re.search(r'\\d+$', row['address']).group(0)"
        if breaking in code or fixing in code:
            bad=breaking in code
            pattern=r',\s*(\d+)$' if bad else r'\d+$'
            with (TASKS/task/'environment/data.csv').open(newline='') as f:
                addresses=[r['address'] for r in csv.DictReader(f)]
            matched=[re.search(pattern,a) for a in addresses]
            if bad:
                assert all(x is None for x in matched)
            else:
                assert all(m and m.group(0)==a[-5:] for m,a in zip(matched,addresses))
            return ('positive' if bad else 'negative', matched_fragment(code,[breaking if bad else fixing]),
                    'Exact emitted postal subexpression on all five original addresses: '
                    + ('no match before unguarded group()' if bad else 'last five digits match all five addresses'))
        if 'repr(' in code and 'print(' in code and 'address' in code:
            return 'diagnostic',matched_fragment(code,['repr(']),'Prints actual address/match; no verified repaired extraction.'
    elif task=='fix_async_worker_queue':
        for phrase,kind in [('if job_id in job_queue:', 'positive'),('if job_id in job_queue._queue:', 'negative')]:
            if phrase in code:
                queue=asyncio.Queue()
                queue.put_nowait('test-job-123')
                if kind=='positive':
                    try: 'test-job-123' in queue
                    except TypeError: pass
                    else: raise AssertionError('Expected Queue membership to fail')
                    reason='Exact membership expression on an asyncio.Queue raises TypeError.'
                else:
                    assert 'test-job-123' in queue._queue
                    reason='The membership check against the backing deque works. It checks removal, not whole-job completion.'
                return kind,matched_fragment(code,[phrase]),reason
        if 'job_queue.qsize()' in code:
            return 'diagnostic',matched_fragment(code,['job_queue.qsize()']),'Inspects queue size; no proof of job execution.'
    elif task=='schedule-vacation' and '--s04-' in context:
        line='UNAVAILABLE: 2025-01-01 to 2025-06-15 (School semester)'
        assert line in (TASKS/task/'environment/get_schedule.py').read_text()
        # Check the first UNAVAILABLE parser (Alice). Other sections may differ.
        block=code.split("# Parse Bob")[0]
        if "end = parts[1].strip().split()[-1].strip('()')" in block:
            end=line.split('to')[1].strip().split()[-1].strip('()')
            assert end=='semester'
            return 'positive',matched_fragment(block,["end = parts[1]"]),"The emitted end expression still returns 'semester'."
        if "end = parts[1].strip().split()[0]" in block:
            end=line.split('to')[1].strip().split()[0]
            assert end=='2025-06-15'
            return 'negative',matched_fragment(block,["end = parts[1]"]),"The emitted first token is the expected end date 2025-06-15."
        if "end_date_part = second_part.split(' (')[0]" in block and 'end = end_date_part.strip()' in block:
            assert line.split('to')[1].strip().split(' (')[0].strip()=='2025-06-15'
            return 'negative',matched_fragment(block,['end_date_part = second_part.split']),"The emitted annotation split retains the expected end date 2025-06-15."
    elif task=='schedule-vacation' and '--s01-' in context:
        block=code.partition('def parse_bob')[2].partition('\ndef ')[0]
        if 'date, status, shift = line.split(",")' in block and 'date.strip(), date.strip()' in block:
            return 'positive',matched_fragment(block,['date, status, shift =']),"The comma split leaves SHIFT: attached to the first date."
        if 'parts = line.strip().split(",")' in block and 'parts[0].strip(), parts[0].strip()' in block:
            return 'positive',matched_fragment(block,['parts = line.strip().split']),"The comma split leaves SHIFT: attached to the first date."
    elif task=='csv-json-jsonl-merger':
        if 'pd.concat(' in code and 'users_emails.append(' not in code:
            return 'negative',matched_fragment(code,['pd.concat(']),'Replaces failing DataFrame.append use with supported pd.concat; local API criterion.'
        if ('all_records = []' in code and 'all_records.append(' in code):
            return 'negative',matched_fragment(code,['all_records.append(']),'Uses list.append instead of DataFrame.append.'
    elif task=='grid-pathfinding':
        if "print(f'Row {i}: {row}')" in code or "print('Row', i, ':', row)" in code:
            return 'negative',matched_fragment(code,["print(f'Row {i}: {row}')","print('Row', i"]),'The emitted diagnostic print expression parses on its own, with no nested quote conflict.'
    return 'unknown',None,'No safely certified behavior under the narrow literal/operation rules.'


def mapped_span(raw,start,end,render):
    pivot=render['insertion_position']; add=render['inserted_chars']
    intervals=[]
    if start<pivot:intervals.append((start,min(end,pivot)))
    if end>pivot:intervals.append((max(start,pivot)+add,end+add))
    return merge_ranges(intervals)


def scopes(message,frag):
    target,spans,render=target_render(message)
    raw=message['content']
    decoder=json.JSONDecoder()
    fields=[]
    for match in re.finditer(r'"(analysis|plan|keystrokes)"\s*:\s*',raw):
        try: value,size=decoder.raw_decode(raw[match.end():])
        except ValueError:continue
        if isinstance(value,str): fields.append((match.group(1),match.end(),match.end()+size,value))
    explanation=[(a+1,min(a+1+240,b-1)) for k,a,b,v in fields if k in ('analysis','plan')]
    assert explanation
    a_local=[]
    for k,a,b,decoded in fields:
        if k!='keystrokes' or frag not in decoded:continue
        encoded=json.dumps(frag,ensure_ascii=False)[1:-1]
        loc=raw.find(encoded,a,b)
        if loc>=0:a_local.extend(mapped_span(raw,loc,loc+len(encoded),render))
    if not a_local:
        raise ValueError('Could not map action fragment '+repr(frag))
    spans['action_local']=merge_ranges(a_local)
    spans['format_local']=merge_ranges([z for a,b in explanation for z in mapped_span(raw,a,b,render)])
    return target,spans,render


def main():
    assert (SAMPLING/'complete.json').exists()
    parser=load_parser()
    specs={c['id']:c for c in get(SAMPLING/'frozen-contexts.json')['contexts']}
    inv={c:[] for c in specs}
    labels=[]
    prefix={}
    for ctx,spec in specs.items():
        original=ROOT/spec['request_path']
        assert sha(original)==spec['request_sha256']
        prefix[ctx]=get(original)['request']['messages']
        assert context_hash(prefix[ctx])==spec['messages_sha256']
        for file in sorted((SAMPLING/'samples'/ctx).glob('*.json')):
            raw=get(file); m=raw['metadata']
            assert m['context']==ctx and m['request_sha256']==spec['request_sha256']
            resp=raw['message'].get('content') or ''
            parsed=parser.parse_response(resp)
            if m['finish_reason']!='stop' or parsed.error:
                lab,frag,why='invalid',None,'Harbor parser rejected output or generation was truncated.'
            else:
                lab,frag,why=judge(spec['task'],ctx,parsed.commands)
            rid=f"{ctx}-s{m['repeat']:02d}"
            record={'id':rid,'context_id':ctx,'task':spec['task'],'seed':m['seed'],'repeat':m['repeat'],
                    'parity':m['seed']%2,'source':str(file.relative_to(ROOT)),'classes':{FAMILY:lab},
                    'python_style':None,'source_sha256':sha(file),'fragment':frag,'label':lab,'reason':why}
            inv[ctx].append(record)
            labels.append(record)
        assert len(inv[ctx])==spec['samples']
    put(SAMPLING/'semantic-labels.json',{'labels':labels,'counts':dict(Counter(r['label'] for r in labels)),
        'selection':'Only literal local repairs/recurrent errors enter ranking. Diagnostics without a verified local repair are separate.'})
    pairs=select_pairs(FAMILY,inv)
    contrasts,coverage=family_contrasts(FAMILY,pairs)
    assert coverage['task_count']>=2
    # Explicit leave-one-task-out, including two-task comparisons, if required.
    chosen={key for p in pairs for key in [p['positive'],p['negative']]}
    outq=[];episodes=[]
    for n,r in enumerate(sorted((r for r in labels if r['id'] in chosen),key=lambda r:r['id']),1):
        target,spans,render=scopes(get(ROOT/r['source'])['message'],r['fragment'])
        messages=[{'role':m['role'],'content':m['content']} for m in prefix[r['context_id']]]
        index=len(messages)
        q={**{k:r[k] for k in ('id','source','source_sha256','task','context_id','reason')},
           'judgment':r['classes'],'repeat':n,'message_index':index,'step_id':None,
           'verifier_reward':int(r['label']=='negative'),'target_char_spans':spans,'rendering':render}
        e={'repeat':n,'source':q['source'],'source_sha256':q['source_sha256'],'reward':q['verifier_reward'],
           'conversations':[*messages,{'role':'assistant','content':target}],
           'assistant_messages':[{'message_index':index,'step_id':None,'copied_context':False}]}
        outq.append(q);episodes.append(e)
    ep=DEST/'query-input-episodes.json';put(ep,{'episodes':episodes})
    put(DEST/'query-plan.json',{'selected_at':now(),'status':'frozen_before_ranking','episodes_path':str(ep.relative_to(ROOT)),
        'episodes_sha256':sha(ep),'source_run':SAMPLING.name,'source_result_sha256':sha(SAMPLING/'result.json'),
        'frozen_contexts_sha256':sha(SAMPLING/'frozen-contexts.json'),'parser_sha256':PARSER_SHA,'queries':outq,
        'families':{FAMILY:{'pairs':pairs,**coverage}},'contrasts':contrasts,'score_sign':'positive supports ineffective response relative to local recovery',
        'scope_semantics':{'format_local':'actual diagnosis/plan passages','action_local':'actual local operation implementing or preserving failing behavior'},
        'label_artifact':'semantic-labels.json','selection':'First same-parity eligible seed on each side, up to two pairs per context. Unknown, invalid and diagnostic-only responses excluded.'})
    print('counts',Counter(r['label'] for r in labels),'pairs',pairs,'coverage',coverage)


if __name__=='__main__':main()
