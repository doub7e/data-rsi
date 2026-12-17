"""Post-hoc exact-fragment recurrence audit from adjacent recorded parser feedback."""
from collections import Counter
import ast
import hashlib
import json
import re
import struct
import zipfile
from common import ROOT,get,now,put,run_path
from behavior_scale_brace import parser
from behavior_scale_rank_review import observed_feedback

DEST=run_path('behavior-scale-parser-provenance')
QUOTE=re.compile(r'(?m)^\s*ERROR: [^\n]*?\|\s*Content:\s*(.+)$')


def literal(text):
    m=QUOTE.search(text)
    if not m:
        return None
    try: value=ast.literal_eval(m[1].strip())
    except (SyntaxError,ValueError):return None
    return value if isinstance(value,str) and value.startswith('{') and value.endswith('}') else None


def arrays(path):
    with zipfile.ZipFile(path) as z:
        def read(name):
            b=z.read(name+'.npy');size=2 if b[6]==1 else 4;n=int.from_bytes(b[8:8+size],'little')
            h=ast.literal_eval(b[8+size:8+size+n].decode().strip());b=b[8+size+n:]
            if h['descr'].startswith('<U'):
                w=4*int(h['descr'][2:]);v=[b[i:i+w].decode('utf-32-le').rstrip(chr(0)) for i in range(0,len(b),w)]
            else:v=[a[0] for a in struct.iter_unpack('<d' if h['descr']=='<f8' else '<q',b)]
            return h['shape'],v
        _,ids=read('turn_index');_,names=read('query_id');(n,k),vals=read('lorif')
        return ids,{name:vals[j*k:(j+1)*k] for j,name in enumerate(names) if name.endswith('__hard_rejection__mean')}


def run():
    fmt=run_path('behavior-scale-retrieval')
    with (fmt/'corpus-labels.jsonl').open() as f:rows=[json.loads(x) for x in f]
    eligible={r['turn']:r for r in rows if r['previous_feedback_status']=='parser_rejected'
              and r['feedback_status'] in ('parser_rejected','accepted_clean','accepted_warning')}
    repeated={k:r for k,r in eligible.items() if r['feedback_status']=='parser_rejected'}
    count=Counter();matched={}
    for k,r in repeated.items():
        a,b=literal(r['previous_feedback_excerpt']),literal(r['feedback_excerpt'])
        if a is None or b is None:group='at_least_one_fragment_undisclosed'
        elif a==b:group='same_disclosed_fragment'
        else:group='different_disclosed_fragments'
        count[group]+=1
        if group=='same_disclosed_fragment':
            matched[k]={'turn':k,'published_row':r['published_row'],'message_index':r['message_index'],
                'task':r['task'],'fragment':a,'previous_feedback_excerpt':r['previous_feedback_excerpt'],
                'next_feedback_excerpt':r['feedback_excerpt'],'previous_feedback_sha256':r['previous_feedback_sha256'],
                'next_feedback_sha256':r['feedback_sha256'],'target_sha256':r['target_sha256'],'ranks':{}}
    ids,scores=arrays(run_path('behavior-scale-format-attribution')/'scores.npz')
    assert ids==[r['turn'] for r in rows] and len(eligible)==697
    for q,v in scores.items():
        order=sorted(range(len(ids)),key=v.__getitem__,reverse=True)
        absolute={ids[i]:j for j,i in enumerate(order,1)}
        within={ids[i]:j for j,i in enumerate((i for i in order if ids[i] in eligible),1)}
        for k,r in matched.items():r['ranks'][q]={'full':absolute[k],'conditional':within[k],'score':v[ids.index(k)]}
    control=[];P=parser()
    for c in get(run_path('behavior-scale-brace-screen')/'natural-cases.json')['cases']:
        d=get(ROOT/c['source'])
        if c['kind']=='original':req=d['request'];msg=d['response']['choices'][0]['message']
        else:req=get(ROOT/d['metadata']['request_path'])['request'];msg=d['message']
        last=req['messages'][-1]
        f=c['proof']['first_selected']
        text=msg['content']; head=text[:c['proof']['action_start']]
        previous=last['content']; s=observed_feedback(last)[0]
        captured=P._extract_json_content(text)[0];assert captured==f
        control.append({'case':c['id'],'task':c['task'],'source':c['source'],'context_id':c['context_id'],
          'kind':c['kind'],'previous_feedback_status':s,'previous_disclosed':literal(previous),
          'current_captured':f,'exact_same_quoted_fragment':s=='parser_rejected' and literal(previous)==f,
          'prior_excerpt':previous[-1100:] if s=='parser_rejected' else previous[-200:],
          'leading_text':head[:760],'parser_error':P.parse_response(text).error})
    independent=DEST/'same-fragment-source-triplets.json'
    if independent.exists():
        for row in get(independent)['source_triplets']:
            event=matched[row['turn']]
            m=row['assistant_target'];pos=m.find(event['fragment']);assert pos>=0
            for k,raw in [('target_sha256',m),('previous_feedback_sha256',row['previous_user']),
                          ('next_feedback_sha256',row['next_user'])]:
                assert hashlib.sha256(raw.encode()).hexdigest()==event[k]
            full=P.parse_response(m)
            vis=P.parse_response(m.split('</think>',1)[-1].strip())
            assert full.error and 'ERROR: '+full.error in row['next_user']
            event.update(stored_target_checked=True,raw_example_file=str(independent.relative_to(ROOT)),
                         raw_example_turn=row['turn'],matched_fragment_in_current_reply=True,
                         stored_reply_excerpt=m[max(0,pos-200):pos+len(event['fragment'])+130],
                         parser_error_on_raw=full.error,parser_error_after_reasoning=vis.error,
                         subsequent_sft_feedback_directly_available=True)
    put(DEST/'repeated-fragment-audit.json',{'at':now(),'posthoc':True,'eligible_after_rejection':len(eligible),
        'repeated_rejections':len(repeated),'partition_of_repeated_rejections':count,
        'benchmark_cases':control,'training_cases':list(matched.values()),
        'definition':'Previous and next user observations explicitly quote an exactly matching brace fragment in an actual parser error. No inference for missing-fields or absent Content. Ranks refer to the previously frozen natural hard rejection score, not the later punctuation query.'})
    for c in control:print(c['case'],c['previous_feedback_status'],c['previous_disclosed'],c['current_captured'],c['exact_same_quoted_fragment'],c['leading_text'][:155])
    print('cohort:',len(eligible),'rejected:',len(repeated),count)
    for k,r in matched.items():
        print(k,r['published_row'],r['message_index'],r['fragment'],[(q.split('__')[0],n['full'],n['conditional']) for q,n in r['ranks'].items()])


if __name__=='__main__':run()
