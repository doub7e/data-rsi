"""Compute the frozen train-side ground truth ahead of H200 scheduling."""
from collections import Counter
from common import finish,get,run_path,state
from behavior_scale_brace_retrieval import cached_corpus,outcomes

RUN='behavior-scale-brace-gold'
def main():
    state(RUN,'running','replay_original_training_feedback')
    source=run_path('behavior-scale-format-attribution')/'index-snapshot.json'
    ids=[i for s in get(source)['shards'] for i in range(s['start'],s['end'])]
    assert len(ids)==len(set(ids))==19968
    rows,_=cached_corpus(ids)
    counts=Counter(r.get('mechanism_search','not_rejected') for r in rows)
    labels=[outcomes(r) for r in rows]
    strict=[r for r in rows if r.get('strict_brace_capture')]
    result={'metrics':{'turns_scanned':len(rows),'recorded_rejections':sum(r['observed_status']=='parser_rejected' for r in rows),
        'full_error_exact_matches':sum(r.get('full_exact') is True for r in rows),'visible_accepted_after_exact_full_rejection':sum(v['exact_full_replay_reject_visible_recovers'] is True for v in labels),
        'strict_brace_capture':len(strict),'strict_gold_distinct_rows':len({r['published_row'] for r in strict}),
        'reasoning_brace_both_replay_accepted':sum(r.get('accepts_both_with_brace_in_reasoning') is True for r in rows)},
        'mechanism_search_counts':counts,'preselected_8981':rows[ids.index(8981)],
        'cache':'runs/behavior-scale-brace-retrieval/corpus-label-cache.json'}
    finish(RUN,result)
    print(result['metrics'],flush=True)
if __name__=='__main__':main()
