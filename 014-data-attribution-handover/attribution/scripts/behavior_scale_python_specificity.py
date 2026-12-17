"""Ask whether the heredoc direction ranks the invocation style *within* Python commands."""
from collections import Counter
import argparse
import json
import os
import re
import sys

import numpy as np
import pyarrow.parquet as pq
from common import ROOT,finish,get,put,run_path,sha,state

DIR=run_path('behavior-scale-python-specificity')
PYTHON=re.compile(r'(?:^|(?:&&|\|\||;)\s*)\s*(?:env\s+)?(?:/usr/bin/)?python(?:3(?:\.\d+)?)?\s+(?:(-c)(?:\s|["\x27])|(?:-\s+)?(<<-?)\s*["\x27]?[A-Za-z_])')
REQUIRED={'analysis','plan','commands'}

def actions(m):
    raw=m['content']
    if raw.startswith('<think>') and '</think>' in raw:
        raw=raw.split('</think>',1)[1]
    dec=json.JSONDecoder()
    for match in re.finditer(r'\{',raw):
        try: obj,_=dec.raw_decode(raw[match.start():])
        except ValueError:continue
        if isinstance(obj,dict) and REQUIRED.issubset(obj) and isinstance(obj['commands'],list):
            return [a['keystrokes'] for a in obj['commands'] if isinstance(a,dict) and isinstance(a.get('keystrokes'),str)]
    return None


def style(m):
    cmds=actions(m)
    if cmds is None:return None
    seen=set()
    for cmd in cmds:
        if not cmd.strip():continue
        # Restrict to an actual invocation on the first physical shell line.
        match=PYTHON.match(cmd.strip().splitlines()[0])
        if match:seen.add('inline' if match.group(1) else 'heredoc')
    if len(seen)==2:return 'both'
    return next(iter(seen),'other')


def load_arrays(stage,id_key):
    with np.load(run_path(stage)/'scores.npz',allow_pickle=False) as f:
        ids=f[id_key].tolist()
        keys=f['query_id'].tolist()
        values={k:f['lorif'][j] for j,k in enumerate(keys) if k.endswith('python_heredoc__mean') or k.endswith('equivalent_python__mean')}
    return ids,values


def auc(scores,y):
    pos=y.sum();neg=len(y)-pos
    if pos==0 or neg==0:return None
    _,ix,counts=np.unique(scores,return_inverse=True,return_counts=True)
    ranks=(counts.cumsum()-(counts-1)/2)[ix]
    return float((ranks[y].sum()-pos*(pos+1)/2)/(pos*neg))


def summary(v,labels,source,lengths,ids,mask):
    ix=np.flatnonzero(mask)
    x=v[ix];y=labels[ix]
    if not len(y):return {'known':0}
    def unique(order):
        used=set(); rows=[]
        for p in order:
            if source[ix[p]] in used:continue
            used.add(source[ix[p]]);rows.append(ix[p])
            if len(rows)==12:break
        return rows
    order=np.argsort(-x,kind='stable')
    hi=unique(order);lo=unique(order[::-1])
    exc={source[j] for j in hi+lo}
    pool=np.array([j for j in ix if source[j] not in exc],dtype=int)
    matched=[]
    for j in hi:
        if len(pool):
            delta=np.abs(lengths[pool]-lengths[j]).sum(axis=1)
            matched.append(pool[np.argsort(delta,kind='stable')[:100]])
    checks=[]
    rng=np.random.default_rng(34813)
    for _ in range(500):
        used=set(); batch=[]
        for pool_i in matched:
            avail=[j for j in pool_i if source[j] not in used]
            if avail:
                pick=int(rng.choice(avail));batch.append(pick);used.add(source[pick])
        if len(batch)==len(hi):checks.append(int(labels[batch].sum()))
    return {'known':len(ix),'positive':int(y.sum()),'base_rate':float(y.mean()),'auc':auc(x,y),
            'top_ids':[ids[j] for j in hi],'bottom_ids':[ids[j] for j in lo],
            'top_positive':int(labels[hi].sum()),'bottom_positive':int(labels[lo].sum()),
            'top_denominator':len(hi),'bottom_denominator':len(lo),
            'matched_mean':float(np.mean(checks)) if checks else None,
            'matched_p95':float(np.quantile(checks,.95)) if checks else None,
            'draws_at_least_top':sum(n>=int(labels[hi].sum()) for n in checks),'draws':len(checks)}


def main(stage):
    state(DIR.name,'running','measure_python_tool_choice',score_run=stage)
    is_b300=stage=='behavior-scale-b300'
    ids,values=load_arrays(stage,'trajectory_index' if is_b300 else 'turn_index')
    hs=get(run_path('behavior-scale-format-attribution')/'index-snapshot.json')
    hids={i for m in hs['shards'] for i in range(m['start'],m['end'])}
    wanted={}
    with (run_path('prepare')/'turns.jsonl').open() as f:
        for line in f:
            t=json.loads(line)
            if t['index'] in hids:wanted.setdefault(t['row'],{})[t['message_index']]=t
            if len(wanted) and t['index']>hs['shards'][-1]['end']:break
    assert len(wanted)==976
    rows={}
    off=0
    for d in get(run_path('assets')/'result.json')['dataset_files']:
        fn=ROOT/d['path']
        for batch in pq.ParquetFile(fn).iter_batches(batch_size=32,columns=['conversations']):
            for j in range(batch.num_rows):
                k=off+j
                if not is_b300 and k not in wanted:continue
                conv=batch.column(0)[j].as_py()
                if is_b300:
                    n=Counter(style(m) for m in conv if m['role']=='assistant')
                    rows[k]=(k,n['heredoc'],n['inline'],n['both'],sum(n.values()),sum(len(m['content']) for m in conv))
                else:
                    for i,t in wanted[k].items():
                        st=style(conv[i])
                        rows[t['index']]=(k,int(st=='heredoc'),int(st=='inline'),int(st=='both'),t['end']-t['start'],t['end']-t['left'])
            off+=batch.num_rows
            if not is_b300 and off>max(wanted):break
        if not is_b300 and off>max(wanted):break
    a=np.array([rows[k] for k in ids]);src=a[:,0];lens=np.log(np.maximum(1,a[:,4:]))
    # Turn-level support is exclusive styles; at trajectory level condition on any direct Python
    # style, then separately compare trajectories with only one of the two styles.
    if is_b300:
        pool=(a[:,1]+a[:,2]+a[:,3]>0) & ~np.isin(src,list(wanted))
        labels=(a[:,1]+a[:,3])>0
        groups={'unseen_any_python_form':pool,
                'unseen_exclusive_form':pool & (a[:,3]==0) & ((a[:,1]==0)|(a[:,2]==0))}
    else:
        labels=a[:,1]>0
        groups={'turn_heredoc_or_inline':(a[:,1]+a[:,2])==1}
    res={k:{g:summary(v,labels,src,lens,ids,eligible) for g,eligible in groups.items()} for k,v in values.items()}
    out={'score_run':stage,'notes':'Restrict to first-line direct Python heredoc or -c in decoded command(s); ranks deduplicate published sources. 500 replicates matched to top lengths only. B300 excludes all 976 H200 source rows.', 'queries':res}
    put(DIR/(stage+'.json'),out)
    print([(k,{g:(e['known'],e.get('auc'),e.get('top_positive'),e.get('matched_mean')) for g,e in v.items()}) for k,v in res.items()],flush=True)

if __name__=='__main__':main(sys.argv[1])
