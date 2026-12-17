"""Evaluate training-turn retrieval against the feedback that actually followed each turn.

Run in the allocated scoring/CPU environment with NumPy and PyArrow. Inputs and
outputs stay in the experiment's runs/. No model or gradient computation occurs.
"""
import argparse
from collections import Counter, defaultdict
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re

from common import ROOT, finish, get, now, progress, put, run_path, sha, state

RUN = 'behavior-scale-retrieval'
DEST = run_path(RUN)
REQUIRED = {'analysis', 'plan', 'commands'}
ACCEPTED = {'accepted_clean', 'accepted_warning'}
ERROR_PRESENT = re.compile(r'^\s*ERROR\s*:', re.MULTILINE | re.IGNORECASE)
PY_HEREDOC = re.compile(r'''(?m)(?:^|&&|;|\|\|)\s*python(?:3(?:\.\d+)?)?\s+(?:-\s+)?<<-?\s*['"]?[A-Za-z_]\w*['"]?''')


def observed_feedback(message):
    if not message or message['role'] != 'user':
        return 'unobserved', ''
    text = message['content'].strip()
    if text.startswith('Current terminal state:'):
        text = text[len('Current terminal state:'):].lstrip()
    header = text.partition('New Terminal Output:')[0]
    if text.startswith('ERROR!! NONE of the actions') and 'tokens' in text[:250]:
        return 'length_rejection', header[:600]
    if text.startswith('Previous response had parsing errors:') and ERROR_PRESENT.search(header):
        return 'parser_rejected', header[:600]
    if text.startswith('Previous response had warnings:') and 'New Terminal Output:' in text:
        return 'accepted_warning', header[:600]
    if text.startswith('New Terminal Output:') or text.startswith('Are you sure you want to mark the task as complete?'):
        return 'accepted_clean', text[:100]
    return 'unknown_feedback', text[:180]


def syntax_proxies(raw):
    # Published conversations often wrap reasoning in <think>...</think>.
    # The content inspected for action JSON starts after this ordinary wrapper.
    answer = raw.strip()
    if answer.startswith('<think>') and '</think>' in answer:
        answer = answer.partition('</think>')[2].strip()
    decoder = json.JSONDecoder()
    valid = None
    bounds = None
    missing = False
    for opening in re.finditer(r'\{', answer):
        try:
            obj, size = decoder.raw_decode(answer[opening.start():])
        except ValueError:
            continue
        if not isinstance(obj, dict):
            continue
        if not REQUIRED <= obj.keys():
            if REQUIRED & obj.keys():
                missing = True
            continue
        if not isinstance(obj['commands'], list):
            continue
        valid = obj
        bounds = (opening.start(), opening.start() + size)
        break
    outside = answer if bounds is None else answer[:bounds[0]] + answer[bounds[1]:]
    heredoc = None
    if valid is not None:
        commands = [c['keystrokes'] for c in valid['commands']
                    if isinstance(c, dict) and isinstance(c.get('keystrokes'), str)]
        heredoc = any(PY_HEREDOC.search(c) for c in commands)
    return {'recognized_action_json': valid is not None,
            'missing_required_proxy': missing and valid is None,
            'think_marker_outside_action': bool(re.search(r'</?think>', outside, flags=re.I)),
            'python_heredoc': heredoc}


def label_turn(turn, messages):
    i = turn['message_index']
    assert messages[i]['role'] == 'assistant'
    raw = messages[i]['content']
    following = messages[i+1] if i+1 < len(messages) else None
    # For a recovery event the previous user must itself be feedback to an
    # actual previous assistant. The initial task prompt is never eligible.
    previous = messages[i-1] if i>=2 and messages[i-2]['role']=='assistant' and messages[i-1]['role']=='user' else None
    previous_status,previous_evidence = observed_feedback(previous)
    status, evidence = observed_feedback(following)
    return {
        'turn': turn['index'], 'published_row': turn['row'], 'message_index': i,
        'task': turn['task'], 'target_tokens': turn['end']-turn['start'],
        'window_tokens': turn['end']-turn['left'],
        'feedback_index': i+1 if following and following['role']=='user' else None,
        'feedback_status': status, 'feedback_excerpt': evidence,
        'previous_feedback_status': previous_status,'previous_feedback_excerpt': previous_evidence,
        'previous_feedback_index': i-1 if previous is not None else None,
        'previous_feedback_sha256': hashlib.sha256(previous['content'].encode()).hexdigest()
                                    if previous is not None else None,
        'target_sha256': hashlib.sha256(raw.encode()).hexdigest(),
        'feedback_sha256': hashlib.sha256(following['content'].encode()).hexdigest()
                           if following and following['role']=='user' else None,
        **syntax_proxies(raw),
    }


def label_corpus(ids, *, labeler=label_turn, dest=DEST):
    import pyarrow.parquet as pq

    wanted = set(ids)
    by_row = defaultdict(list)
    last = max(ids)
    with (run_path('prepare')/'turns.jsonl').open() as ledger:
        for line in ledger:
            t = json.loads(line)
            if t['index'] > last:
                break
            if t['index'] in wanted:
                by_row[t['row']].append(t)
    if sum(map(len,by_row.values())) != len(ids):
        raise ValueError('Score IDs differ from prepared ledger')
    last_row = max(by_row)
    offset = 0
    rows = {}
    corpus_sources = []
    for item in get(run_path('assets')/'result.json')['dataset_files']:
        if offset > last_row:
            break
        path = ROOT/item['path']
        if sha(path) != item['sha256']:
            raise ValueError(f'Published corpus checksum failed for {path.name}')
        corpus_sources.append({'path':item['path'],'sha256':item['sha256']})
        parquet = pq.ParquetFile(path)
        for batch in parquet.iter_batches(batch_size=32,columns=['conversations']):
            for idx in range(batch.num_rows):
                if offset+idx not in by_row:
                    continue
                messages = batch.column(0)[idx].as_py()
                for t in by_row[offset+idx]:
                    rows[t['index']] = labeler(t,messages)
            offset += batch.num_rows
            if offset>last_row:
                break
    if set(rows)!=wanted:
        raise ValueError('Some retained turns are absent in the source corpus')
    ordered = [rows[i] for i in ids]
    tmp = dest/'corpus-labels.jsonl.partial'
    with tmp.open('w') as output:
        for row in ordered:
            output.write(json.dumps(row,ensure_ascii=False)+'\n')
    os.replace(tmp,dest/'corpus-labels.jsonl')
    return ordered,corpus_sources


def outcomes(row):
    status = row['feedback_status']
    known = status in ACCEPTED | {'parser_rejected'}
    prior_rejected = row['previous_feedback_status'] == 'parser_rejected'
    prior_warning = row['previous_feedback_status'] == 'accepted_warning'
    post_rejection = prior_rejected and known
    post_warning = prior_warning and known
    parser_errors = [line.strip().lower() for line in row['feedback_excerpt'].splitlines()
                     if ERROR_PRESENT.match(line)]
    return {
        'repeated_rejection_after_rejection': status=='parser_rejected' if post_rejection else None,
        'strict_recovery_after_rejection': status=='accepted_clean' if post_rejection else None,
        'warning_recovery_after_rejection': status=='accepted_warning' if post_rejection else None,
        'strict_after_warning': status=='accepted_clean' if post_warning else None,
        'parser_rejected': status=='parser_rejected' if known else None,
        'reported_missing_fields': (status=='parser_rejected' and any(
            'missing required fields' in line for line in parser_errors)) if known else None,
        'reported_invalid_json': (status=='parser_rejected' and any(
            'no valid json' in line or 'invalid json' in line for line in parser_errors)) if known else None,
        'accepted_warning': status=='accepted_warning' if status in ACCEPTED else None,
        'think_marker_outside_action': row['think_marker_outside_action'],
        'missing_required_proxy': row['missing_required_proxy'],
        'python_heredoc': row['python_heredoc'],
    }


def statistics(labels, indexes):
    result = {}
    for key in labels[0]:
        values = [labels[i][key] for i in indexes]
        n = sum(v is not None for v in values)
        count = sum(v is True for v in values)
        result[key] = {'positive': count,'known': n,'unknown': len(values)-n,
                       'rate': count/n if n else None}
    return result


def ranked_unique(order, rows, k):
    selected = []
    used = set()
    for index in order:
        i = int(index)
        source = rows[i]['published_row']
        if source not in used:
            selected.append(i)
            used.add(source)
        if len(selected)==k:
            break
    return selected


def controls(np, rows, source_ids, lengths, extremes, k, seed):
    rng=np.random.default_rng(seed)
    excluded={rows[i]['published_row'] for i in extremes}
    available=~np.isin(source_ids,list(excluded))
    random=[]
    for ref in rng.choice(extremes,size=k,replace=False):
        pool=np.flatnonzero(available)
        if not len(pool):
            break
        distance=np.abs(lengths[pool]-lengths[ref]).sum(axis=1)
        nearest=np.argsort(distance,kind='stable')[:100]
        i=int(rng.choice(pool[nearest]))
        available &= source_ids!=source_ids[i]
        random.append(i)
    return random


def auc(np, scores, values):
    # Empirical probability that a positive turn outranks a negative turn,
    # giving half credit to tied scores. Unknown labels never enter either side.
    pos=scores[np.array([x is True for x in values])]
    neg=np.sort(scores[np.array([x is False for x in values])])
    if not len(pos) or not len(neg):
        return None
    low=np.searchsorted(neg,pos,side='left')
    high=np.searchsorted(neg,pos,side='right')
    return float((low+high).mean()/(2*len(neg)))


def write_tables(report):
    import csv
    table = DEST/'rank-review.csv'
    tmp = table.with_suffix('.partial')
    with tmp.open('w', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(['query','method','phenotype','group','positive','known','unknown',
                         'rate','rate_minus_background','auc_high_score_positive'])
        for q,methods in report['queries'].items():
            for method,r in methods.items():
                for outcome,bg in report['background'].items():
                    for group in ('top','bottom','random','corpus'):
                        v = bg if group=='corpus' else r[group]['statistics'][outcome]
                        delta = (v['rate'] - bg['rate']
                                 if v['rate'] is not None and bg['rate'] is not None else None)
                        writer.writerow([q,method,outcome,group,v['positive'],v['known'],v['unknown'],
                                         v['rate'],delta,r['auc_high_score_positive'][outcome]])
    os.replace(tmp,table)

def review(args):
    import numpy as np

    score_run=run_path(args.score_run)
    npz=score_run/'scores.npz'
    with np.load(npz,allow_pickle=False) as data:
        ids=data['turn_index'].tolist()
        names=data['query_id'].tolist()
        arrays={m:data[m] for m in args.method}
    if len(ids)!=len(set(ids)) or len(names)!=len(set(names)):
        raise ValueError('Non-unique positions in scores')
    snapshot=get(score_run/'index-snapshot.json')
    stored=[i for s in snapshot['shards'] for i in range(s['start'],s['end'])]
    if stored!=ids:
        raise ValueError('Score turn order differs from retained shard records')
    selected=args.query or names
    if len(set(selected))!=len(selected) or set(selected)-set(names):
        raise ValueError('Unknown or duplicate query filter')
    if any(v.shape!=(len(names),len(ids)) or not np.isfinite(v).all() for v in arrays.values()):
        raise ValueError('Invalid scores')
    state(RUN,'running','read_original_assistant_and_following_observation')
    rows,corpus_sources=label_corpus(ids, dest=DEST)
    labels=[outcomes(r) for r in rows]
    background=statistics(labels,range(len(rows)))
    source_ids=np.array([r['published_row'] for r in rows])
    if args.top_k>len(set(source_ids))//3:
        raise ValueError('top-k leaves insufficient independent control sources')
    lengths=np.log(np.array([[r['target_tokens'],r['window_tokens']] for r in rows],dtype=float))
    known={k:[r[k] for r in labels] for k in labels[0]}
    post_reject=np.array([i for i,r in enumerate(labels)
                          if r['repeated_rejection_after_rejection'] is not None], dtype=int)
    results={}
    for step,key in enumerate(selected,1):
        results[key]={}
        row=names.index(key)
        for method,scores in arrays.items():
            values=scores[row]
            high=ranked_unique(np.argsort(-values,kind='stable'),rows,args.top_k)
            low=ranked_unique(np.argsort(values,kind='stable'),rows,args.top_k)
            sample=controls(np,rows,source_ids,lengths,high+low,args.top_k,args.seed)
            report={}
            for group,ix in [('top',high),('bottom',low),('random',sample)]:
                report[group]={'statistics':statistics(labels,ix),
                               'items':[{'turn':ids[i],'published_row':rows[i]['published_row'],
                                         'message_index':rows[i]['message_index'],'score':float(values[i]),
                                         'feedback_status':rows[i]['feedback_status']} for i in ix]}
            # A rare gate is easily absent from an unrestricted top-k. Rank
            # again among comparable turns with known feedback after rejection.
            conditional={}
            if len(post_reject):
                qualified=[rows[i] for i in post_reject]
                qlabels=[labels[i] for i in post_reject]
                qvalues=values[post_reject]
                k=min(args.top_k,len(set(source_ids[post_reject])))
                upper=ranked_unique(np.argsort(-qvalues,kind='stable'),qualified,k)
                lower=ranked_unique(np.argsort(qvalues,kind='stable'),qualified,k)
                random=controls(np,qualified,source_ids[post_reject],lengths[post_reject],
                                upper+lower,k,args.seed)
                for group,idx in [('top',upper),('bottom',lower),('random',random)]:
                    conditional[group]={'turn_ids':[qualified[i]['turn'] for i in idx],
                                        'statistics':statistics(qlabels,idx)}
            report['conditional_rank_among_known_after_rejection']=conditional
            report['auc_high_score_positive']={k:auc(np,values,v) for k,v in known.items()}
            results[key][method]=report
        progress(RUN,step,len(selected),'rank_review')
    report={'score_run':args.score_run,'score_sha256':sha(npz),'source_dataset_files':corpus_sources,
            'indexed_turns':len(rows),'indexed_trajectories':len(set(source_ids)),
            'background':background,'feedback_class_counts':dict(Counter(r['feedback_status'] for r in rows)),
            'after_rejection_feedback_counts':dict(Counter(r['feedback_status'] for r in rows
                if r['previous_feedback_status']=='parser_rejected')),
            'top_k':args.top_k,'seed':args.seed,'queries':results,
            'denominators':'Recorded parser rejection against known accepted turns; warnings only among known accepted; unobserved final turns and length rejections are unknown. Heredoc measured among turns with recognized JSON commands.',
            'selection':'Ranks de-duplicate source trajectory within each tail. Uniformly select random controls from nearest 100 log-length matches outside both tails. AUC uses all individually scored turns.'}
    put(DEST/'rank-review.json',report)
    write_tables(report)
    finish(RUN,{'metrics':{'scored_queries':len(selected),'indexed_turns':len(rows),
                            'indexed_trajectories':len(set(source_ids)),
                            'post_rejection_known_outcomes':background['repeated_rejection_after_rejection']['known'],
                            'repeated_rejection_after_rejection':background['repeated_rejection_after_rejection']['positive'],
                            'strict_recovery_after_rejection':background['strict_recovery_after_rejection']['positive'],
                            'warning_recovery_after_rejection':background['warning_recovery_after_rejection']['positive'],
                            'recorded_parser_rejections':background['parser_rejected']['positive'],
                            'known_parser_outcomes':background['parser_rejected']['known']},
                'source_run':args.score_run,'report':'rank-review.json'})


if __name__=='__main__':
    parser=argparse.ArgumentParser(__doc__)
    parser.add_argument('--score-run',default='behavior-scale-format-attribution')
    parser.add_argument('--query',action='append',help='Exact query ID; repeat to select several')
    parser.add_argument('--method',action='append',choices=['lorif','dot','double_damping'])
    parser.add_argument('--top-k',type=int,default=12)
    parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--output-run',default=RUN)
    args=parser.parse_args()
    if Path(args.output_run).name!=args.output_run:
        parser.error('Invalid review run')
    RUN=args.output_run
    DEST=run_path(RUN)
    if Path(args.score_run).name!=args.score_run or args.top_k<1:
        parser.error('Invalid run or cutoff')
    args.method=args.method or ['lorif','dot']
    with (DEST/'worker.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            review(args)
        except Exception as error:
            state(RUN,'failed','retrieval_review_error',error=f'{type(error).__name__}: {error}')
            raise
