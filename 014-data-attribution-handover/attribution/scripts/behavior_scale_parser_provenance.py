"""Compare exact parser replay to the adjacent recorded rejection in five SFT rows."""
import hashlib
import json
from pathlib import Path

from behavior_scale_format import load_parser,PARSER_SHA,REV
from behavior_scale_rank_review import observed_feedback,syntax_proxies
from common import ROOT,run_path,get,put,finish,state

RUN='behavior-scale-parser-provenance'
OUT=run_path(RUN)


def replay(parser,text):
    r=parser.parse_response(text)
    selected,_=parser._extract_json_content(text)
    return {'error':r.error,'warning':r.warning,'commands':len(r.commands),
        'first_selected_fragment':selected[:180],'state':'rejected' if r.error else 'accepted'}


def main():
    state(RUN,'running','replay_five_actual_parser_rejections')
    labels=run_path('behavior-scale-retrieval')/'corpus-labels.jsonl'
    chosen={}
    with labels.open() as f:
        for line in f:
            r=json.loads(line)
            if r['feedback_status']=='parser_rejected' and r['published_row'] not in chosen:
                chosen[r['published_row']]=r
                if len(chosen)==5:
                    break
    assert len(chosen)==5 and max(chosen)<128
    preview=run_path('prepare')/'data/train.jsonl'
    parser=load_parser()
    cases=[]
    with preview.open() as f:
        for line in f:
            d=json.loads(line)
            rid=d['published_row']
            if rid not in chosen:
                continue
            r=chosen[rid]
            i=r['message_index']
            msgs=d['conversations']
            assert msgs[i]['role']=='assistant' and msgs[i+1]['role']=='user'
            raw=msgs[i]['content'];following=msgs[i+1]['content']
            assert hashlib.sha256(raw.encode()).hexdigest()==r['target_sha256']
            assert hashlib.sha256(following.encode()).hexdigest()==r['feedback_sha256']
            assert observed_feedback(msgs[i+1])[0]=='parser_rejected'
            visible=raw.strip()
            if visible.startswith('<think>') and '</think>' in visible:
                visible=visible.partition('</think>')[2].strip()
            whole=replay(parser,raw)
            sliced=replay(parser,visible)
            observed=following.partition('ERROR: ')[2].split('\nWARNINGS:')[0].split('\n\nPlease fix')[0].strip()
            cases.append({'turn':r['turn'],'published_row':rid,'target_index':i,'feedback_index':i+1,
                  'target_sha256':r['target_sha256'],'feedback_sha256':r['feedback_sha256'],
                  'recorded_error':observed,'has_regular_think_wrapper':visible!=raw.strip(),
                  'selected_in_reasoning':bool(whole['first_selected_fragment'] and
                    raw.find(whole['first_selected_fragment'])<raw.find('</think>') and raw.find('</think>')>=0),
                  'exact_full_replay':whole,'after_reasoning_wrapper':sliced,
                  'full_error_matches':whole['error']==observed,
                  'after_wrapper_error_matches':sliced['error']==observed,
                  'loose_action_recognized':syntax_proxies(raw)['recognized_action_json']})
            if len(cases)==len(chosen):
                break
    assert len(cases)==len(chosen)
    put(OUT/'examples.json',{'sampling':'first five recorded rejected turns on different published rows',
        'source_dataset':get(run_path('assets')/'result.json')['dataset_revision'],'parser_sha256':PARSER_SHA,
        'parser_repo_revision':REV,'cases':cases})
    finish(RUN,{'metrics':{'cases':len(cases),'full_error_exact_matches':sum(c['full_error_matches'] for c in cases),
        'visible_error_exact_matches':sum(c['after_wrapper_error_matches'] for c in cases),
        'visible_accepted':sum(c['after_reasoning_wrapper']['state']=='accepted' for c in cases),
        'first_fragment_in_reasoning':sum(c['selected_in_reasoning'] for c in cases)},
        'note':'Execution-time API bytes are unavailable for these published training rows. Replay agreements test compatibility of observed artifacts; they do not identify a specific publisher-side normalization.'})
    for c in cases:print(c['turn'],c['recorded_error'][:100],c['full_error_matches'],c['exact_full_replay']['first_selected_fragment'][:110],c['after_reasoning_wrapper']['state'])


if __name__=='__main__':main()
