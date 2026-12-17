"""Audit leading think tags in native replies, published targets, and the SFT token store."""
from collections import Counter, defaultdict
import hashlib
import json
import re
from pathlib import Path

from common import ROOT, get, put, run_path, state, progress, finish, sha

RUN = 'thinking-tag-provenance'
D = run_path(RUN)
A = run_path('behavior-native-parser-attribution')
S = run_path('behavior-native-parser-sampling')
OPEN, CLOSE = 151667, 151668
TAG = re.compile(r'</?think>')
ACTION = re.compile(r'\{\s*"(?:analysis|plan|commands|task_complete)"\s*:')
NAMES = {
    'second_open_before_first_close': '开头双 <think>，第一个未闭合',
    'empty_then_second_open': '第一个思考块为空，随后再次开块',
    'empty_without_second_open': '第一个思考块为空，没有第二块',
    'unclosed_at_end': '整条回复结束仍有未闭合开标签',
    'never_closes': '以 <think> 开头，整条回复没有闭合标签',
    'first_json_like_before_close': '首个类似动作的 JSON 片段在闭合标签之前',
    'no_think_tags': '整条目标无思考标签',
}


def classify(text):
    text = text.lstrip()
    action = ACTION.search(text)
    end = action.start() if action else len(text)
    head = text[:end]
    tags = list(TAG.finditer(text))
    names = []
    if not tags:
        return ['no_think_tags'], tags, bool(action)
    if not head.startswith('<think>'):
        return names, tags, bool(action)
    if len(tags) >= 2:
        a, b = tags[:2]
        if b[0] == '<think>' and not text[a.end():b.start()].strip():
            names.append('second_open_before_first_close')
        if b[0] == '</think>' and not text[a.end():b.start()].strip():
            following = text[b.end():]
            names.append('empty_then_second_open' if following.lstrip().startswith('<think>')
                         else 'empty_without_second_open')
    depth = 0
    for match in tags:
        if match[0]=='<think>':
            depth += 1
        else:
            depth = max(0,depth-1)
    if depth:
        names.append('unclosed_at_end')
    if not any(m[0]=='</think>' for m in tags):
        names.append('never_closes')
    first_close = next((m.start() for m in tags if m[0]=='</think>'), None)
    if action and first_close is not None and end<first_close:
        names.append('first_json_like_before_close')
    return names, tags, bool(action)
    if len(tags) >= 2:
        a, b = tags[:2]
        if b[0] == '<think>' and not head[a.end():b.start()].strip():
            names.append('second_open_before_first_close')
        if b[0] == '</think>' and not head[a.end():b.start()].strip():
            following = head[b.end():]
            names.append('empty_then_second_open' if following.lstrip().startswith('<think>')
                         else 'empty_without_second_open')
    depth = 0
    for match in tags:
        if match[0]=='<think>':
            depth += 1
        else:
            depth = max(0,depth-1)
    if action and depth:
        names.append('opening_unclosed_before_action')
        if len(tags) == 1:
            names.append('single_open_unclosed_before_action')
    return names, tags, bool(action)


def benchmark(tok, included):
    rows = []
    totals = Counter()
    for f in sorted((S/'samples').glob('*/*.json')):
        x = get(f)
        end = x['native']['completion_token_ids']
        prompt = x['native']['prompt_token_ids']
        text = tok.decode(end,skip_special_tokens=False,clean_up_tokenization_spaces=False)
        labels, marks, action = classify(text)
        meta=x['metadata'];rid=f'{meta["context"]}-s{meta["repeat"]:02d}'
        rows.append({'id':rid,'query_included':rid in included,'finish_reason':meta['finish_reason'],
                     'labels':labels,'has_action_marker':action,
                     'completion_think_positions':[[i,t] for i,t in enumerate(end) if t in (OPEN,CLOSE)],
                     'prompt_tail_ids':prompt[-8:],'first_ids':end[:16],
                     'raw_prefix':text[:700] if labels else None,
                     'api_reasoning_prefix':(x['message'].get('reasoning') or x['message'].get('reasoning_content') or '')[:210],
                     'api_content_prefix':(x['message'].get('content') or '')[:230],
                     'path':str(f.relative_to(ROOT))})
        for label in labels:totals[label]+=1
    assert len(rows)==336
    put(D/'benchmark-native.json',{'all':dict(totals),'query':dict(Counter(k for row in rows if row['query_included'] for k in row['labels'])),'rows':rows})
    return rows


def raw_snapshot():
    """Yield pinned published source rows in global index order."""
    import pyarrow.parquet as pq
    for item in get(run_path('assets')/'result.json')['dataset_files']:
        path=ROOT/item['path']
        if sha(path)!=item['sha256']:raise ValueError(f'Published data changed: {path.name}')
        for batch in pq.ParquetFile(path).iter_batches(batch_size=32,columns=['conversations']):
            yield from batch.column(0).to_pylist()


def main():
    import pyarrow as pa
    import numpy as np
    from transformers import AutoTokenizer

    state(RUN,'running','match_real_generated_ids_and_scan_training')
    assets=get(run_path('assets')/'result.json')
    tok=AutoTokenizer.from_pretrained(ROOT/assets['model_path'],local_files_only=True)
    assert [tok.convert_tokens_to_ids(x) for x in ('<think>','</think>')]==[OPEN,CLOSE]
    plan=get(A/'query-plan.json')
    included={q['id'] for q in plan['queries']}
    benchmark(tok,included)
    scores={}
    with np.load(A/'audit-scores.npz',allow_pickle=False) as z:
        ids=z['turn_index'];sep=z['query_id'].tolist().index('full__hard_rejection__mean')
        for method in ('exact','rank128'):
            grades=z[method][sep];order=np.argsort(-grades,kind='stable')
            scores[method]={int(ids[k]):(j,float(grades[k])) for j,k in enumerate(order,1)}
    assert scores['exact'].keys()==scores['rank128'].keys() and len(scores['exact'])==19968
    top={k:{i for i,(rank,v) in t.items() if rank<=20} for k,t in scores.items()}
    manifest=get(run_path('prepare')/'result.json')['artifacts']
    row_path=run_path('prepare')/'rows.arrow';ledger_path=run_path('prepare')/'turns.jsonl'
    assert sha(row_path)==manifest['rows.arrow']['sha256'] and sha(ledger_path)==manifest['turns.jsonl']['sha256']
    raw_turns=defaultdict(list)
    with ledger_path.open() as source:
        for line in source:
            t=json.loads(line);raw_turns[t['row']].append(t)
    table=pa.ipc.open_file(pa.memory_map(str(row_path),'r')).read_all()
    counts={n:Counter() for n in ('published','stored_tokens','h200','exact_top20','rank128_top20')}
    source_rows={n:defaultdict(set) for n in counts}
    matches=[]
    example_bank=defaultdict(list)
    mismatches=[]
    shape_examples=defaultdict(list)
    shape_limit=6
    def record(pool,names,row):
        counts[pool]['all']+=1
        for k in names:
            counts[pool][k]+=1;source_rows[pool][k].add(row)
    for row,msgs in enumerate(raw_snapshot()):
        whole=table['ids'][row].values.to_numpy(zero_copy_only=False)
        for turn in raw_turns[row]:
            idx,j=turn['index'],turn['message_index'];msg=msgs[j]
            assert msg['role']=='assistant'
            raw=msg['content'];rare,tags,acts=classify(raw)
            ids=whole[turn['start']:turn['end']]
            loc=np.flatnonzero((ids==OPEN)|(ids==CLOSE))
            tag_ids=ids[loc].tolist()
            raw_event_ids=[OPEN if m[0]=='<think>' else CLOSE for m in TAG.finditer(raw)]
            if tag_ids!=raw_event_ids:
                stored=tok.decode(ids.tolist(),skip_special_tokens=False,clean_up_tokenization_spaces=False)
                token_rare=classify(stored)[0]
                mismatches.append({'turn':idx,'row':row,'raw_tags':raw_event_ids,'token_tags':tag_ids,'raw_labels':rare,'tok_labels':token_rare})
            elif len(loc)>=2 and loc[1]-loc[0]<=4:
                # Check the actual undecoded IDs between the first two tags against text classification.
                native_prefix=tok.decode(ids[:loc[1]+1].tolist(),skip_special_tokens=False,clean_up_tokenization_spaces=False)
                t0=TAG.search(native_prefix)
                t1=TAG.search(native_prefix,t0.end()) if t0 else None
                if t0 and t1 and native_prefix.lstrip().startswith('<think>'):
                    gap_is_empty=not native_prefix[t0.end():t1.start()].strip()
                    empty_class=any(x in rare for x in ('second_open_before_first_close','empty_then_second_open','empty_without_second_open'))
                    if gap_is_empty!=empty_class:
                        stored=tok.decode(ids.tolist(),skip_special_tokens=False,clean_up_tokenization_spaces=False)
                        token_rare=classify(stored)[0]
                        mismatches.append({'turn':idx,'row':row,'raw_labels':rare,'tok_labels':token_rare,'reason':'leading token whitespace mismatch'})
                    else:
                        token_rare=rare
                else:
                    stored=tok.decode(ids.tolist(),skip_special_tokens=False,clean_up_tokenization_spaces=False)
                    token_rare=classify(stored)[0]
            else:
                token_rare=rare
            record('published',rare,row);record('stored_tokens',token_rare,row)
            if idx in scores['exact']:record('h200',token_rare,row)
            for method in top:
                if idx in top[method]:record(method+'_top20',token_rare,row)
            if not (rare or token_rare):continue
            status='matches' if set(rare)==set(token_rare) else 'raw/token differ'
            t={'turn':idx,'published_row':row,'message_index':j,'task':turn.get('task'),
               'published_labels':rare,'indexed_labels':token_rare,'label_agreement':status,
               'has_action_marker':acts,'tag_positions':[[int(i),int(ids[i])] for i in loc],
               'first_token_ids':ids[:16].tolist(),
               'rank_exact':scores['exact'].get(idx,[None,None])[0],'rank128':scores['rank128'].get(idx,[None,None])[0],
               'target_sha256':hashlib.sha256(raw.encode()).hexdigest()}
            matches.append(t)
            for k in set(rare+token_rare):
                mode=k+'_indexed' if idx in scores['exact'] else k+'_outside'
                want=len(shape_examples[mode])<shape_limit and row not in shape_examples[mode]
                if want:
                    shape_examples[mode].append(row)
                    example_bank[idx]=dict(t,target=raw,previous=msgs[j-1]['content'] if j else None,
                                            following=msgs[j+1]['content'] if j+1<len(msgs) else None)
        if (row+1)%500==0:progress(RUN,row+1,9437,'scan_published_and_token_store')
    assert counts['published']['all']==205393 and counts['h200']['all']==19968
    assert all(counts[m+'_top20']['all']==20 for m in top)
    out={'labels':NAMES,'denominators':{k:dict(v) for k,v in counts.items()},
         'distinct_source_trajectories_by_label':{k:{b:len(c) for b,c in xs.items()} for k,xs in source_rows.items()},
         'raw_and_token_checks':{'tag_id_or_whitespace_differences':len(mismatches),'examples':mismatches[:30]},
         'notes':'Audit the full target for unclosed tags; initial blocks classify doubling and empty blocks. JSON-like text before close may be a quoted example and does not count as unclosed. Check against the exact special-token sequence of the training target. Labels can overlap.'}
    put(D/'counts.json',out)
    put(D/'training-matches.json',matches)
    put(D/'training-examples.json',sorted(example_bank.values(),key=lambda row:row['turn']))
    progress(RUN,9437,9437,'training_and_benchmark_tag_audit')
    b=get(D/'benchmark-native.json')
    metrics={'published_training_turns':205393,'h200_turns':19968,'native_samples':336}
    for label in NAMES:
        metrics['training_'+label]=counts['stored_tokens'][label]
        metrics['h200_'+label]=counts['h200'][label]
        metrics['native_'+label]=b['all'].get(label,0)
    finish(RUN,{'metrics':metrics,'census':'counts.json','source_examples':'training-examples.json','benchmarks':'benchmark-native.json'})
    print(metrics,flush=True)

if __name__=='__main__':main()

