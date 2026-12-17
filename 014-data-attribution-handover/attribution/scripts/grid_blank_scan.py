"""Read supervised token IDs to measure source support for pathological output loops."""
from collections import Counter,defaultdict
from itertools import groupby
import json
import re
from pathlib import Path

import numpy as np
import pyarrow as pa
from transformers import AutoTokenizer
from common import ROOT,finish,get,progress,put,run_path,state

RUN='behavior-blank-loop-screen'
D=run_path(RUN)
KEY='"commands"'
NL=re.compile(r'\n+')
N_LEVELS=(8,32,64,128,1024)
T_LEVELS=(4,8,16,32,128,1024)
THRESHOLD=16

def stretches(ids):
    if len(ids)==0:
        return []
    edges=np.r_[0,np.flatnonzero(ids[1:]!=ids[:-1])+1,len(ids)]
    return [(int(a),int(b-a),int(ids[a])) for a,b in zip(edges[:-1],edges[1:]) if b-a>=4]

def main():
    tok=AutoTokenizer.from_pretrained(ROOT/get(run_path('assets')/'result.json')['model_path'],local_files_only=True)
    decode=tok.backend_tokenizer.decode
    owned={i for sh in get(run_path('behavior-scale-format-attribution')/'index-snapshot.json')['shards'] for i in range(sh['start'],sh['end'])}
    table=pa.ipc.open_file(pa.memory_map(str(run_path('prepare')/'rows.arrow'),'r')).read_all()
    turns=defaultdict(list)
    for line in (run_path('prepare')/'turns.jsonl').open():
        t=json.loads(line);turns[t['row']].append((t['index'],t['message_index'],t['start'],t['end']))
    counts=defaultdict(Counter); per_source=defaultdict(lambda:defaultdict(set))
    leaders=defaultdict(dict); details=[]; corpus=Counter()
    def record(pool,row,kind,v,thresholds,example):
        if kind not in leaders[pool] or v>leaders[pool][kind]['max']:
            leaders[pool][kind]={'max':v,'example':example}
        for level in thresholds:
            if v>=level:
                name=kind+'_ge_'+str(level);counts[pool][name]+=1;per_source[pool][name].add(row)
    for row in sorted(turns):
        ids=table['ids'][row].values.to_numpy(zero_copy_only=False)
        for tid,j,start,end in turns[row]:
            arr=ids[start:end]
            assert 0<start<end<=len(ids)
            raw=decode(arr.tolist(),skip_special_tokens=False)
            before=raw.split(KEY,1)[0]; has_key=len(before)<len(raw)
            max_n=max((len(m[0]) for m in NL.finditer(before)),default=0)
            max_run=0;winning=None;white=0;aux=[]
            for pos,wide,token in stretches(arr):
                prefix=decode(arr[:pos].tolist(),skip_special_tokens=False)
                if KEY in prefix:break
                glyph=decode([token],skip_special_tokens=False)
                if glyph and glyph.isspace(): white=max(white,wide)
                if wide>max_run: max_run=wide;winning=[pos,token,glyph]
                if wide>=THRESHOLD:aux.append({'length':wide,'token':token,'glyph_repr':repr(glyph)[:65],'pos':pos})
            if max_n>=128 or max_run>=THRESHOLD:
                details.append({'turn':tid,'source_row':row,'message_index':j,'target_tokens':end-start,'h200':tid in owned,
                    'newlines_before_key':max_n,'max_identical_pre_key':max_run,'max_identical_whitespace_pre_key':white,
                    'token_examples':aux[:5],'has_commands_key':has_key,'excerpts':[before[max(0,m.start()-45):m.start()+10] for m in list(re.finditer(r'\n{128,}',before))[:2]]})
            for pool in (('b300','h200') if tid in owned else ('b300',)):
                counts[pool]['turns']+=1;counts[pool]['target_tokens']+=end-start
                for kind,val,levels in [('pre_key_newlines',max_n,N_LEVELS),('pre_key_same_token',max_run,T_LEVELS),('pre_key_same_whitespace_token',white,T_LEVELS)]:
                    record(pool,row,kind,val,levels,{'turn':tid,'source_row':row,'message_index':j,'token_details':winning if kind=='pre_key_same_token' else None})
        if (row+1)%250==0:progress(RUN,row+1,len(turns),'read_exact_supervised_spans')
    assert counts['b300']['turns']==205393 and counts['b300']['target_tokens']==79642069 and counts['h200']['turns']==19968
    samples=[]
    for p in sorted((run_path('tbv2-completion-rollouts')/'jobs').glob('*/*/attempts/000/agent/probe-calls/call-*.json')):
        obj=get(p);choice=obj['response']['choices'][0];content=choice['message'].get('content') or ''
        before=content.split(KEY,1)[0]
        n=max((len(m[0]) for m in NL.finditer(before)),default=0)
        corpus['total_calls']+=1;corpus['length_calls']+=choice['finish_reason']=='length'
        if n<128:continue
        ids=np.asarray(tok.backend_tokenizer.encode(before,add_special_tokens=False).ids)
        run=max(stretches(ids),key=lambda x:x[1],default=(0,0,None))
        samples.append({'source':str(p.relative_to(ROOT)),'task':p.parts[-7].rsplit('--',1)[0],'max_consecutive_newlines':n,
                'token_run':run[1],'repeated_token':int(run[2]) if run[2] is not None else None,
                'token_glyph':decode([run[2]],skip_special_tokens=False) if run[2] is not None else None,'returned_tokens':obj['response']['usage']['completion_tokens'],
                'finish':choice['finish_reason'],'has_key_anywhere':KEY in content})
    data={'counts':dict(counts),'row_counts':{k:{n:len(s) for n,s in m.items()} for k,m in per_source.items()},'maxima':dict(leaders),
          'model_screen':dict(corpus),'model_cases':samples,'training_cases':details,'boundary':'First literal quoted commands key (or end of reply); source text decoded from exactly the already-supervised, shifted target span. Repetition counts are before that key. Literal newlines exclude backslash escapes.'}
    put(D/'source-screen.json',data)
    completion=[x['token_run'] for x in samples]
    facts={'natural_precommand_whitespace_cases':len(samples),'natural_whitespace_length_failures':sum(x['finish']=='length' for x in samples),'source_b300_supervised_turns':counts['b300']['turns'],'source_h200_supervised_turns':counts['h200']['turns'],'b300_turns_128_literal_newlines':counts['b300']['pre_key_newlines_ge_128'],'h200_turns_128_literal_newlines':counts['h200']['pre_key_newlines_ge_128'],'b300_turns_16_same_whitespace_token':counts['b300']['pre_key_same_whitespace_token_ge_16'],'min_model_token_run':min(completion,default=0)}
    put(D/'screen-metrics.json',facts)
    progress(RUN,len(turns),len(turns),'source_scan_complete')
    print(json.dumps(facts),flush=True)
if __name__=='__main__':main()
