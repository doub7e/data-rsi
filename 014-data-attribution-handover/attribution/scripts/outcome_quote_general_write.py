"""Secondary CPU audit of general quoted file-heredoc recognition in existing frozen score matrices."""
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import re
import shlex
import sys
import numpy as np
import pyarrow.parquet as pq
from behavior_scale_brace import parser
from behavior_scale_python_specificity import auc
from common import ROOT,put,get,sha,run_path,now,progress,state,finish
R='outcome-quote-general-write';D=run_path(R);G=run_path('outcome-quote-gold')
AC={'accepted_warning','accepted_clean'}
STAGES=['outcome-quote-attribution','outcome-quote-support-attribution','outcome-quote-b300','outcome-quote-support-b300']
def read(path):
    with path.open() as f:
        for l in f:yield json.loads(l)
def text_hash(s):
    import hashlib
    return hashlib.sha256(s.encode()).hexdigest()
def alt_cmd(cmd):
    s=cmd.strip()
    if '\n' in s or '$(' in s or '`' in s or not re.match(r'^(?:/usr/bin/|/bin/)?(?:echo|printf)\s',s):return None
    m=re.search(r"""(?<![\d<>&])(?P<op>>>?)\s*(?P<path>'[\w./-]+'|"[\w./-]+"|[\w./-]+)\s*$""",s)
    if not m:return None
    dest=m['path'].strip("'"+'"')
    if dest.startswith(('/dev/','/proc/','/sys/')) or dest in ('.','..','-'):return None
    try:
        lx=shlex.shlex(s[:m.start()],posix=True,punctuation_chars='|&;<>');lx.whitespace_split=True;lx.commenters=''
        tok=list(lx)
    except ValueError:return None
    if len(tok)<2 or any(not t or all(z in '|&;<>' for z in t) for t in tok):return None
    return dest
def controls():
    out=D/'other-writes.json'
    if out.is_file() and get(out)['script_sha']==sha(__file__):return get(out)['items']
    p=parser();gold=iter(read(G/'training-units.jsonl'));candidates=[];row=0;processed=0
    for f in get(run_path('assets')/'result.json')['dataset_files']:
        path=ROOT/f['path'];assert sha(path)==f['sha256']
        for batch in pq.ParquetFile(path).iter_batches(batch_size=24,columns=['conversations']):
            for ms in batch.column(0).to_pylist():
                for j,msg in enumerate(ms):
                    if msg['role']!='assistant':continue
                    lab=next(gold);assert (lab['published_row'],lab['message_index'])==(row,j)
                    processed+=1
                    if lab['feedback'] not in AC or not re.search(r'\b(?:echo|printf)\b',msg['content']):continue
                    result=p.parse_response(msg['content'].split('</think>')[-1])
                    if result.error:continue
                    for k,cmd in enumerate(result.commands):
                        dest=alt_cmd(cmd.keystrokes)
                        if dest:candidates.append({'turn':lab['turn'],'published_row':row,'message_index':j,'command_index':k,'file':dest,'command_sha256':text_hash(cmd.keystrokes)})
                row+=1
            if row%350<24:progress(R,row,9437,'scale_blind_echo_printf_labels')
    assert processed==205393 and next(gold,None) is None
    put(out,{'script_sha':sha(__file__),'definition':'Accepted standalone one-line echo/printf with final single literal file redirection; no pipes, dynamic destination, fd or nested command substitution. Evidence is an accepted requested command.','items':candidates})
    return candidates
def ranking(v,y,mask,ids,source,length,opp,sens,kind):
    idx=np.flatnonzero(mask);ind=idx[np.argsort(-v[idx],kind='stable')];full=np.argsort(-v,kind='stable')
    def unique(ix):
        used=set();r=[]
        for i in ix:
            if source[i] not in used:
                used.add(source[i]);r.append(i)
                if len(r)==12:break
        return np.array(r,dtype=int)
    def head(ix):
        return {'ids':[ids[j] for j in ix],'hits':int(y[ix].sum()),'sensitive':int(sens[ix].sum()),'n':len(ix),'n_accepted':int((opp[ix]>0).sum())}
    hi=unique(ind);lo=unique(ind[::-1]);pool=idx[~np.isin(source[idx],source[np.r_[hi,lo]])]
    rng=np.random.default_rng(1203);static={};matched=[]
    for j in hi:
        dist=np.abs(length[pool]-length[j]).sum(1);static[j]=pool[np.argsort(dist,kind='stable')[:100]]
    for draw in range(100):
        used=set();s=[]
        for j in hi:
            t=static[j];allowed=[x for x in t if source[x] not in used]
            if len(allowed)==0:break
            i=int(rng.choice(allowed));used.add(source[i]);s.append(i)
        if len(s)==len(hi):matched.append(s)
    def first(ix):
        hits=np.flatnonzero(sens[ix])
        return {'rank':int(hits[0])+1,'id':ids[ix[hits[0]]]} if len(hits) else None
    stats={'known':len(idx),'positive':int(y[idx].sum()),'auc':auc(v[idx],y[idx]),'raw_unscreened_top':head(full[:12]),'raw_unscreened_bottom':head(full[-12:][::-1]),
           'raw_top':head(ind[:12]),'raw_bottom':head(ind[-12:][::-1]),'unique_top':head(hi),'unique_bottom':head(lo),'full_first_sensitive':first(full),
           'eligible_first_sensitive':first(ind),'among_all_writes_first_sensitive':first(full[y[full]]),'n_known_sources':len(set(source[idx])),
           'matched_mean':float(np.mean([y[a].sum() for a in matched])) if matched else None,'matched_p95':float(np.quantile([y[a].sum() for a in matched],.95)) if matched else None,
           'matched_first':head(np.array(matched[0],dtype=int)) if matched else None,'matched_total':len(matched)}
    if kind=='trajectory':
        total=0;correct=0.
        for op in np.unique(opp[idx]):
            z=idx[opp[idx]==op];tant=int(y[z].sum());pairs=tant*(len(z)-tant)
            if pairs:
                total+=pairs;correct+=pairs*auc(v[z],y[z])
        stats['equal_opportunity_auc']=float(correct/total) if total else None;stats['matched_opportunity_pairs']=total
    return stats
