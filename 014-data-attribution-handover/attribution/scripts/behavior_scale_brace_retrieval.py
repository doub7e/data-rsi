"""Independent train-side audit for explanation-brace capture using pinned parser replay."""
from collections import Counter
import csv
import hashlib
import fcntl
import re
import json
import os
from pathlib import Path
from common import ROOT,finish,get,progress,put,run_path,sha,state
from behavior_scale_brace import parser,rescue
from behavior_scale_rank_review import ACCEPTED,auc,controls,label_corpus,observed_feedback,ranked_unique,statistics

RUN='behavior-scale-brace-retrieval'
DEST=run_path(RUN)
SCORE=run_path('behavior-scale-brace-attribution')


def labeler(p):
    def label(t,msgs):
        i=t['message_index']
        assert msgs[i]['role']=='assistant'
        raw=msgs[i]['content']
        following=msgs[i+1] if i+1<len(msgs) and msgs[i+1]['role']=='user' else None
        before=msgs[i-1] if i>=2 and msgs[i-2]['role']=='assistant' else None
        prior=observed_feedback(before)[0]
        status,snippet=observed_feedback(following)
        r={'turn':t['index'],'published_row':t['row'],'message_index':i,'task':t['task'],
           'target_tokens':t['end']-t['start'],'window_tokens':t['end']-t['left'],
           'prior_feedback':prior,'observed_status':status,'next_index':i+1 if following else None,
           'target_sha256':hashlib.sha256(raw.encode()).hexdigest(),
           'next_feedback_sha256':hashlib.sha256(following['content'].encode()).hexdigest() if following else None}
        opening=raw.find('</think>') if raw.strip().startswith('<think>') else -1
        r['literal_brace_in_reasoning']=opening>=0 and bool(re.search(r'\{[^{}\n]{0,120}\}',raw[:opening]))
        if status!='parser_rejected':
            if status in ACCEPTED and r['literal_brace_in_reasoning']:
                raw_check=p.parse_response(raw)
                vis_check=p.parse_response(raw[opening+len('</think>'):].strip())
                r['accepts_both_with_brace_in_reasoning']=not raw_check.error and not vis_check.error
            return r
        observed=following['content'].partition('ERROR: ')[2].split('\nWARNINGS:')[0].split('\n\nPlease fix')[0].strip()
        full=p.parse_response(raw)
        surface=raw.strip()
        wrapped=surface.startswith('<think>') and '</think>' in surface
        surface=surface.partition('</think>')[2].strip() if wrapped else surface
        visible=p.parse_response(surface)
        kind,proof=rescue(p,raw) if full.error==observed else ('full_replay_mismatch',None)
        strong=bool(proof and wrapped and not visible.error)
        r.update(recorded_error=observed[:300],full_error=full.error[:300],visible_error=visible.error[:300],
            feedback_excerpt=snippet,full_exact=full.error==observed,has_reasoning_wrapper=bool(wrapped),
            visible_recovers=not bool(visible.error),mechanism_search=kind,strict_brace_capture=strong)
        if proof:r['proof']=proof
        return r
    return label


def outcomes(r):
    rejected=r['observed_status']=='parser_rejected';accepted=r['observed_status'] in ACCEPTED
    exact=bool(r.get('full_exact'))
    known=accepted or (rejected and exact)
    hit=r.get('strict_brace_capture',False)
    # The all-turn measure estimates retrieval for this *verified operational
    # phenotype*. It does not assert that all other turns are mechanistic negatives.
    return {'recorded_rejection':rejected if accepted or rejected else None,
            'exact_full_replay_reject_visible_recovers':bool(exact and r.get('visible_recovers')) if known else None,
            'strict_brace_capture':hit if known else None,
            'strict_capture_among_exact_rejections':hit if rejected and exact else None,
            'strict_capture_vs_known_other_mechanism':(True if hit else False
                if rejected and exact and r.get('visible_error')==r.get('recorded_error')
                   and r.get('mechanism_search')!='verified_brace_capture' else None),
            'strict_capture_after_prior_rejection':hit if known and r['prior_feedback']=='parser_rejected' else None,
            'prefix_brace_conditional':(True if hit and r['literal_brace_in_reasoning'] else False
                 if r.get('accepts_both_with_brace_in_reasoning') else None)}



def cached_corpus(ids):
    key={'ids_sha256':hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
         'labeler_sha256':sha(Path(__file__)),
         'rescue_sha256':sha(ROOT/'scripts/behavior_scale_brace.py'),
         'parser_sha256':sha(run_path('behavior-scale-brace-screen')/'pinned_parser.py')}
    path=DEST/'corpus-labels.jsonl';proof=DEST/'corpus-label-cache.json'
    with (DEST/'corpus-labels.lock').open('a') as stream:
        fcntl.flock(stream,fcntl.LOCK_EX)
        if path.exists() and proof.exists():
            m=get(proof)
            if m['key']==key and sha(path)==m['label_sha256']:
                with path.open() as f:rows=[json.loads(l) for l in f]
                assert [r['turn'] for r in rows]==ids
                return rows,m['source_files']
        rows,files=label_corpus(ids,labeler=labeler(parser()),dest=DEST)
        put(proof,{'key':key,'label_sha256':sha(path),'source_files':files})
        put(DEST/'diagnostic-turn-8981.json',rows[ids.index(8981)])
        return rows,files

def main():
    import numpy as np
    state(RUN,'running','train_side_oracle_and_gold')
    scorefile=SCORE/'scores.npz'
    with np.load(scorefile,allow_pickle=False) as f:
        names=f['query_id'].tolist();ids=f['turn_index'].tolist()
        vals={k:f[k] for k in ('lorif','dot','double_damping')}
    assert ids==[i for s in get(SCORE/'index-snapshot.json')['shards'] for i in range(s['start'],s['end'])]
    assert len(ids)==len(set(ids)) and len(names)==len(set(names))
    assert all(v.shape==(len(names),len(ids)) and np.isfinite(v).all() for v in vals.values())
    rows,files=cached_corpus(ids)
    labels=[outcomes(r) for r in rows]
    domain=np.arange(len(rows))
    bg=statistics(labels,domain)
    src=np.array([r['published_row'] for r in rows]);lens=np.log(np.array([[r['target_tokens'],r['window_tokens']] for r in rows],dtype=float))
    arrays={k:[v[k] for v in labels] for k in labels[0]}
    hit=np.array([r.get('strict_brace_capture') is True for r in rows])
    concrete={}
    rank_results={}
    conditional=np.array([i for i,r in enumerate(rows) if r.get('full_exact')],dtype=int)
    def rank_group(values,ix):
        if len(ix)==0:return {}
        rr=[rows[i] for i in ix];k=min(12,len(set(src[ix])))
        hi=ranked_unique(np.argsort(-values[ix],kind='stable'),rr,k)
        lo=ranked_unique(np.argsort(values[ix],kind='stable'),rr,k)
        random=controls(np,rr,src[ix],lens[ix],hi+lo,k,42)
        groups={}
        for name,indices in [('top',hi),('bottom',lo),('random',random)]:
            actual=[int(ix[i]) for i in indices]
            groups[name]={'statistics':statistics(labels,actual),'turn_ids':[ids[i] for i in actual],
                          'known_gold_turns':[ids[i] for i in actual if hit[i]]}
        return groups
    for j,q in enumerate(names):
        rank_results[q]={};concrete[q]={}
        for method,data in vals.items():
            score=data[j]; order=np.argsort(-score,kind='stable')
            rank_results[q][method]={'all_turns':rank_group(score,domain),
             'among_exact_rejections':rank_group(score,conditional),
             'auc_high_score_positive':{k:auc(np,score,v) for k,v in arrays.items()}}
            eligible=[(rk,int(i)) for rk,i in enumerate(order,1) if hit[i]][:5]
            concrete[q][method]=[{'rank_all':rk,'score':float(score[i]),'turn':ids[i],
                'published_row':rows[i]['published_row'],'message_index':rows[i]['message_index'],
                'recorded_error':rows[i]['recorded_error'],'first_fragment':rows[i]['proof']['first_selected'],
                'edits':rows[i]['proof']['edits']} for rk,i in eligible]
        progress(RUN,j+1,len(names),'score_enrichment')
    report={'score_source':SCORE.name,'score_sha256':sha(scorefile),'source_parquet':files,
      'n':len(rows),'background':bg,'actual_rejections':sum(r['observed_status']=='parser_rejected' for r in rows),
      'exact_rejection_replays':len(conditional),'search_counts':Counter(r.get('mechanism_search','not_rejected') for r in rows),
      'definitions':'Strict gold requires adjacent actual parser rejection, matching full SFT error string, acceptance after removing the normal reasoning wrapper, plus a proved brace-only minimal edit before the exact final action. Unknown outcomes excluded. Corpus error counts refer to observable stored strings, not original historical API bytes.',
      'results':rank_results,'highest_ranked_gold':concrete}
    put(DEST/'rank-review.json',report)
    put(DEST/'diagnostic-turn-8981.json',rows[ids.index(8981)])
    tmp=DEST/'rank-review.csv.partial'
    with tmp.open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['query','method','pool','tail','phenotype','positive','known','unknown','rate','auc'])
        for q,methods in rank_results.items():
            for method,res in methods.items():
                for pool in ('all_turns','among_exact_rejections'):
                    for group,z in res[pool].items():
                        for k,v in z['statistics'].items():
                            w.writerow([q,method,pool,group,k,v['positive'],v['known'],v['unknown'],v['rate'],res['auc_high_score_positive'][k]])
    os.replace(tmp,DEST/'rank-review.csv')
    finish(RUN,{'metrics':{'training_turns':len(rows),'actual_parser_rejections':report['actual_rejections'],
        'exact_full_rejection_replay':len(conditional),'strict_brace_capture_turns':int(hit.sum()),
        'queries':len(names)},'rank_evidence':'rank-review.json','diagnostic_turn':'diagnostic-turn-8981.json'})


if __name__=='__main__':main()
