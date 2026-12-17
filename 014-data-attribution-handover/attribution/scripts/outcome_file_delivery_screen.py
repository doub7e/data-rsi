"""Feasibility scan of real task instructions; no dataset commands are executed."""
from collections import Counter
import hashlib
import json
import re
from pathlib import Path
import pyarrow.parquet as pq
from common import ROOT,get,put,run_path,sha,progress
from behavior_scale_build_plan import clean_string
from behavior_scale_format import classify_response
from behavior_scale_brace import parser
RUN='outcome-file-delivery-feasibility';D=run_path(RUN)
NAME=re.compile(r"(?<![\w.-])(?:[./~\w-]+/)*[\w-]+\.(?:csv|tsv|jsonl?|ndjson|txt|parquet|arrow|npy|npz|pkl|pickle|h5|hdf5|pdf|png|svg|html|xlsx|zip|tar|gz|out|dat|xml|ya?ml|toml)\b|/(?:app|workspace|output|results?)/[\w/.-]+",re.I)
ACTION=re.compile(r'\b(?:save|write|output|store|generate|produce|deliver|create|export|persist|redirect|serialize|emit|place|saved|written|stored|outputted)\b',re.I)
def md_plain(s):
    return re.sub(r'```[^\n]*\n.*?```',' ',s,flags=re.S)
def first_prompt(ms):
    raw=ms[0]['content']
    return raw.rsplit('Task Description:',1)[-1].split('Current terminal state:')[0].split('Current Terminal State:')[0].strip()
def shared_rows():
    snap=get(run_path('behavior-scale-all-draws-attribution')/'index-snapshot.json')
    ids={i for sh in snap['shards'] for i in range(sh['start'],sh['end'])};rows=set()
    for line in (run_path('prepare')/'turns.jsonl').open():
        t=json.loads(line)
        if t['index'] in ids:rows.add(t['row'])
        if t['index']>=maxid:break
    return rows
def main():
    p=parser(); sources=get(run_path('assets')/'result.json')['dataset_files']
    rows=shared_rows();samples=[];families=Counter();inside=Counter();both=Counter();broad=0
    with (D/'prompt-candidates.jsonl').open('w') as f:
        idx=0
        for item in sources:
            path=ROOT/item['path'];assert sha(path)==item['sha256'];file=pq.ParquetFile(path)
            fields=[k for k in ['conversations','task','trial_name','dataset','source'] if k in file.schema_arrow.names]
            for batch in file.iter_batches(batch_size=16,columns=fields):
                for ex in batch.to_pylist():
                    ms=ex['conversations'];s=first_prompt(ms);head=s.splitlines()[0]
                    task=ex.get('task') or ex.get('trial_name') or 'unknown';fam=re.sub(r'[-_]\d+$','',str(task))
                    families[fam]+=1;inside[fam]+=int(idx in rows)
                    if idx%400==0 or len(samples)<4:samples.append({'row':idx,'task':task,'title':head[:180]})
                    names=sorted(set(m.group(0) for m in NAME.finditer(s)))
                    if names:broad+=1
                    plain=md_plain(s);raw_contexts=[]
                    for m in NAME.finditer(plain):
                        a=max(0,m.start()-140);b=min(len(plain),m.end()+130);sub=plain[a:b];hit=m.group(0)
                        if ACTION.search(sub):raw_contexts.append({'file':hit,'excerpt':sub})
                    if names or raw_contexts:
                        candidates={c['file'] for c in raw_contexts}
                        uses=[]
                        if candidates:
                            for j,msg in enumerate(ms):
                                if msg['role']!='assistant':continue
                                text=msg['content'].split('</think>')[-1]
                                if not any(t in text for t in candidates):continue
                                parsed=p.parse_response(text)
                                if parsed.error:continue
                                used=[t for t in candidates if any(t in c.keystrokes for c in parsed.commands)]
                                if used:
                                    uses.append({'message_index':j,'named':sorted(used),'action_sha256':hashlib.sha256(text.encode()).hexdigest()})
                        row={'published_row':idx,'task':task,'in_h200_sources':idx in rows,'title':head,'named':names,'matched_contexts':raw_contexts,'action_mentions':uses,'instruction':s[:5500]}
                        f.write(json.dumps(row,ensure_ascii=False)+'\n')
                        if raw_contexts:both[fam]+=1
                    idx+=1
                progress(RUN,idx,9437,'screening_training_task_instructions')
    assert idx==9437
    put(D/'corpus-screen.json',{'rows':idx,'h200_sources':len(rows),'families':dict(families),'h200_families':dict(inside),
        'rows_naming_any_supported_file':broad,'rows_with_local_write_verb_and_file_by_family':dict(both),'rows_sampled_across_corpus':samples,
        'candidate_sha256':sha(D/'prompt-candidates.jsonl'),'policy':'Broad candidates include filenames inside examples; directions required as a deliverable are adjudicated separately.'})
    dests={'log-summary':'summary.csv','jsonl-aggregator':'aggregates.json','jq-data-processing':'active_users_report.json','pandas-etl':'result.csv','csv-json-jsonl-merger':'merged_records.csv'}
    training=[]
    rollout=run_path('tbv2-completion-rollouts')
    for trial in get(rollout/'result.json')['trials']:
        target=dests.get(trial['task']);base=trial.get('probe_calls')
        if not target or not base:continue
        for call in sorted((ROOT/base).glob('call-*.json')):
            x=get(call);choice=x['response']['choices'][0]
            if choice.get('finish_reason')!='stop':continue
            msg=choice['message'];score=p.parse_response(msg.get('content') or '')
            if score.error:continue
            for ci,cmd in enumerate(score.commands):
                text=cmd.keystrokes
                if target in text or (target=='summary.csv' and any(k in text for k in ['ERROR','WARNING']) and ('grep' in text or 'print' in text or 'awk' in text)):
                    training.append({'task':trial['task'],'trial':trial['id'],'source':str(call.relative_to(ROOT)),'source_sha256':sha(call),'command_index':ci,'command':text})
    put(D/'benchmark-commands.json',training)
    print('rows',idx,'families',families,'broad',broad,'both',both,'benchmark commands',len(training))
if __name__=='__main__':
    maxid=max(sh['end'] for sh in get(run_path('behavior-scale-all-draws-attribution')/'index-snapshot.json')['shards'])-1
    main()
