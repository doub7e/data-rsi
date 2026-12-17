"""Validate B300 trajectory influence against recorded parser feedback and Python heredoc usage."""
from collections import Counter
import json
import os

from common import ROOT, get, put, run_path, sha
from behavior_scale_rank_review import ACCEPTED, observed_feedback, syntax_proxies, auc, controls


def label_corpus(ledger, dest):
    import pyarrow.parquet as pq

    features = []
    source_files = []
    for file in get(run_path('assets')/'result.json')['dataset_files']:
        path = ROOT/file['path']
        if sha(path) != file['sha256']:
            raise ValueError(f'Invalid corpus checksum for {path.name}')
        source_files.append({'path':file['path'],'sha256':file['sha256']})
        for batch in pq.ParquetFile(path).iter_batches(batch_size=16,columns=['conversations']):
            for row in batch.column(0).to_pylist():
                index = len(features)
                if index not in ledger or ledger[index]['row'] != index:
                    raise ValueError(f'Unexpected trajectory index {index}')
                metadata = ledger[index]
                feedback = Counter()
                post_reject = Counter()
                post_warning = Counter()
                target_count = 0
                json_count = 0
                heredoc_count = 0
                for i,message in enumerate(row):
                    if message['role'] != 'assistant':
                        continue
                    target_count += 1
                    following = row[i+1] if i+1 < len(row) else None
                    status,_ = observed_feedback(following)
                    feedback[status] += 1
                    preceding = row[i-1] if i else None
                    previous_status,_ = observed_feedback(preceding)
                    if previous_status=='parser_rejected':
                        post_reject[status] += 1
                    if previous_status=='accepted_warning':
                        post_warning[status] += 1
                    proxy = syntax_proxies(message['content'])['python_heredoc']
                    if proxy is not None:
                        json_count += 1
                        heredoc_count += int(proxy)
                known = sum(feedback[k] for k in ACCEPTED) + feedback['parser_rejected']
                features.append({'published_row':index, 'assistant_turns':target_count,
                    'target_tokens':metadata['end']-metadata['start'],
                    'window_tokens':metadata['end']-metadata['left'],
                    'known_feedback_turns':known,'parser_rejected_turns':feedback['parser_rejected'],
                    'known_accepted_turns':sum(feedback[k] for k in ACCEPTED),
                    'accepted_warning_turns':feedback['accepted_warning'],
                    'post_reject_known':sum(post_reject[k] for k in ACCEPTED|{'parser_rejected'}),
                    'repeat_reject':post_reject['parser_rejected'],
                    'strict_recovery':post_reject['accepted_clean'],
                    'warning_recovery':post_reject['accepted_warning'],
                    'post_warning_known':sum(post_warning[k] for k in ACCEPTED|{'parser_rejected'}),
                    'warning_to_clean':post_warning['accepted_clean'],
                    'post_reject_unknown':sum(post_reject.values())-sum(post_reject[k] for k in ACCEPTED|{'parser_rejected'}),
                    'known_action_json_turns':json_count,'python_heredoc_turns':heredoc_count,
                    'feedback_statuses':dict(feedback)})
    if len(features) != len(ledger):
        raise ValueError(f'{len(features)} corpus rows for {len(ledger)} indexed trajectories')
    tmp = dest/'trajectory-labels.jsonl.partial'
    with tmp.open('w') as stream:
        for row in features:
            stream.write(json.dumps(row)+'\n')
    os.replace(tmp,dest/'trajectory-labels.jsonl')
    return features,source_files


PHENOTYPES = {'parser_rejected':('parser_rejected_turns','known_feedback_turns'),
              'python_heredoc':('python_heredoc_turns','known_action_json_turns'),
              'accepted_warning':('accepted_warning_turns','known_accepted_turns'),
              'repeat_reject':('repeat_reject','post_reject_known'),
              'strict_recovery':('strict_recovery','post_reject_known'),
              'warning_recovery':('warning_recovery','post_reject_known'),
              'warning_to_clean':('warning_to_clean','post_warning_known')}


def summarize(rows, indices, phenotypes=PHENOTYPES):
    result = {}
    for name,(pos,den) in phenotypes.items():
        observed = [rows[int(i)] for i in indices if rows[int(i)][den]>0]
        n = len(observed)
        yes = sum(r[pos]>0 for r in observed)
        total = sum(r[den] for r in observed)
        successes = sum(r[pos] for r in observed)
        result[name] = {'ever_positive':yes,'known_trajectories':n,'unknown_trajectories':len(indices)-n,
            'ever_rate':yes/n if n else None,
            'mean_within_trajectory_rate':sum(r[pos]/r[den] for r in observed)/n if n else None,
            'positive_turns':successes,'known_turns':total,'pooled_turn_rate':successes/total if total else None}
    return result


def ranks(np, x):
    _,inverse,counts=np.unique(x,return_inverse=True,return_counts=True)
    return (counts.cumsum()-(counts+1)/2)[inverse]


def spearman(np, x, y):
    if len(x)<2 or np.ptp(x)==0 or np.ptp(y)==0:
        return None
    return float(np.corrcoef(ranks(np,x),ranks(np,y))[0,1])



def opportunity_matched_auc(np,scores,ever,opportunities):
    """P(score(positive)>score(negative)) among trajectory pairs of equal exposure."""
    total=0
    weighted=0.
    strata=0
    positive=np.asarray([v is True for v in ever])
    for count in np.unique(opportunities):
        if count<=0:
            continue
        same=np.flatnonzero(opportunities==count)
        pos=scores[same[positive[same]]]
        neg=np.sort(scores[same[~positive[same]]])
        if not len(pos) or not len(neg):
            continue
        pair_count=len(pos)*len(neg)
        weighted+=float((np.searchsorted(neg,pos,side='left')+np.searchsorted(neg,pos,side='right')).sum())/2
        total+=pair_count
        strata+=1
    return {'auc':weighted/total if total else None,'pairs':total,'mixed_opportunity_strata':strata}

def review_pool(np,scores,names,rows,phenotypes=PHENOTYPES):
    n=len(rows)
    source_ids = np.array([row['published_row'] for row in rows])
    k=12
    all_ix=np.arange(n)
    lengths=np.log(np.array([[max(1,r['target_tokens']),max(1,r['window_tokens'])] for r in rows]))
    turns=np.array([r['assistant_turns'] for r in rows])
    background=summarize(rows,all_ix,phenotypes)
    queries={}
    for j,key in enumerate(names):
        methods={}
        for method,array in scores.items():
            v=np.asarray(array[j])
            order=np.argsort(-v,kind='stable')
            high=order[:k].tolist()
            low=np.argsort(v,kind='stable')[:k].tolist()
            sample=controls(np,rows,source_ids,lengths,high+low,k,42)
            groups={}
            for group,idx in [('top',high),('bottom',low),('random',sample)]:
                groups[group]={'statistics':summarize(rows,idx,phenotypes),'items':[
                    {**rows[i],'score':float(v[i])} for i in idx]}
            associations={}
            for label,(numerator,denominator) in phenotypes.items():
                ever=[(r[numerator]>0) if r[denominator] else None for r in rows]
                keep=np.array([r[denominator]>0 for r in rows])
                rates=np.array([r[numerator]/r[denominator] for r in rows if r[denominator]])
                opportunities=np.array([r[denominator] for r in rows])
                groups_auc=auc(np,v,ever)
                associations[label]={'auc_ever':groups_auc, 'spearman_within_trajectory_rate':spearman(np,v[keep],rates),
                    'opportunity_count_alone_auc_ever':auc(np,opportunities,ever),
                    'auc_ever_equal_opportunities':opportunity_matched_auc(np,v,ever,opportunities),
                    'spearman_score_with_opportunity_count':spearman(np,v,opportunities)}
            methods[method]={**groups,'associations':associations,
                             'spearman_score_with_assistant_turn_count':spearman(np,v,turns)}
        queries[key]=methods
    return {'index_size':n,'background':background,'queries':queries}


def h200_source_rows():
    # Retained shards are intentionally noncontiguous.
    index = run_path('index')/'factors'
    wanted = set()
    for marker in index.glob('shard-*.json'):
        row=get(marker)
        wanted.update(range(row['start'],row['end']))
    if len(wanted)!=19968:
        raise ValueError('Unexpected retained H200 scope')
    sources=set()
    with (run_path('prepare')/'turns.jsonl').open() as stream:
        for line in stream:
            turn=json.loads(line)
            if turn['index'] in wanted:
                sources.add(turn['row'])
                wanted.remove(turn['index'])
                if not wanted:
                    break
    if wanted or len(sources)!=976:
        raise ValueError('H200 source coverage mismatch')
    return sources


def review(scores,names,ledger,dest):
    import numpy as np

    dest.mkdir(parents=True,exist_ok=True)
    rows,files=label_corpus(ledger,dest)
    n=len(rows)
    if n!=9437 or len(set(names))!=len(names):
        raise ValueError('Unexpected trajectory count or duplicate query IDs')
    if any(arr.shape != (len(names),n) or not np.isfinite(arr).all() for arr in scores.values()):
        raise ValueError('Incompatible full-trajectory scores')
    old=h200_source_rows()
    kept=[i for i,r in enumerate(rows) if r['published_row'] not in old]
    if len(kept)!=8461:
        raise ValueError('Invalid unseen source pool')
    all_report=review_pool(np,scores,names,rows)
    heldout=review_pool(np,{m:a[:,kept] for m,a in scores.items()},names,[rows[i] for i in kept])
    report={**all_report,'index_unit':'published trajectory','source_dataset_files':files,
            'heldout_excluding_h200':heldout, 'excluded_h200_source_rows':sorted(old),
            'heldout_note':'Held-out here means ranking and evaluation restricted to 8461 previously unindexed source trajectories. The supplied B300 curvature used all 9437 training trajectories.',
            'top_k':12,'seed':42,
            'denominators':'Parser rejection uses accepted_clean, accepted_warning, and parser_rejected observed next feedback. Final/unobserved and length rejection are unknown. Heredoc rate uses turns with recognized JSON commands. Conditional repeat_reject, strict_recovery and warning_recovery require the immediate preceding user observation to record parser_rejected AND current outcome to be known. warning_to_clean conditions instead on previous accepted_warning. Unknown or zero-opportunity trajectories excluded from each corresponding rate and AUC.',
            'interpretation':'Ever-event rate increases with the number of observed opportunities. Inspect equal-trajectory mean within-trajectory rate, score/length associations, and nearest log target/replay-length controls alongside ever-event AUC. Full-trajectory score cannot localize a particular turn.'}
    put(dest/'trajectory-rank-review.json',report)
    return report
