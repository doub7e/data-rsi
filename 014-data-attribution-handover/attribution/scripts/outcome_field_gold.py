"""Score-blind AST labels inside terminal commands, with a deliberately broader lexical baseline."""
from collections import Counter
import ast
import json
import os
import re
import shlex
import textwrap
from pathlib import Path
import pyarrow.parquet as pq
from behavior_scale_python_specificity import actions
from behavior_scale_rank_review import observed_feedback
from common import ROOT,get,put,run_path,progress,sha,state

D=run_path('outcome-field-selection-retrieval')
HEREDOC=re.compile(r"<<-?\s*(['\"]?)([A-Za-z_]\w*)\1\s*(?:;.*)?$",re.M)
LITERAL=re.compile(r'\.\s*r?split\s*\([^()\n]{0,120}\)\s*\[\s*(-\s*1|0)\s*\]')
INDEX=re.compile(r'\[\s*(-\s*1|0)\s*\]')

def scripts(command):
    lines=command.splitlines()
    i=0
    while i<len(lines):
        line=lines[i]
        hit=HEREDOC.search(line)
        if hit:
            term=hit[2]; j=i+1
            while j<len(lines) and lines[j].strip()!=term:j+=1
            body='\n'.join(lines[i+1:j])
            python_target=(bool(re.search(r'(?:^|[\s;&|])python(?:3(?:\.\d+)?)?\s+(?:-\s+)?<<',line))
                           or bool(re.search(r'\b(?:cat|tee)\b[^\n]*\.py(?:[\'"\s]|$)',line)))
            if python_target:yield body
            if re.search(r'\b(?:git\s+apply|apply_patch|patch)\b',line):
                for added in body.splitlines():
                    if added.startswith('+') and not added.startswith('+++'):yield added[1:].strip()
            i=j+1
            continue
        if re.search(r'\bpython(?:3(?:\.\d+)?)?\s+-c',line):
            try:parts=shlex.split(command[command.index(line):])
            except ValueError:parts=[]
            for j in range(len(parts)-2):
                if re.fullmatch(r'(?:.*/)?python(?:3(?:\.\d+)?)?',parts[j]) and parts[j+1]=='-c':
                    yield parts[j+2];break
        i+=1

def index_value(n):
    if isinstance(n,ast.Constant) and type(n.value)==int:return n.value
    if isinstance(n,ast.UnaryOp) and isinstance(n.op,ast.USub) and isinstance(n.operand,ast.Constant) and type(n.operand.value)==int:return -n.operand.value
    return None

def extractions(body):
    try:tree=ast.parse(textwrap.dedent(body))
    except (SyntaxError,ValueError,RecursionError):return
    for node in ast.walk(tree):
        if not isinstance(node,ast.Subscript):continue
        value=node.value; pos=index_value(node.slice)
        if pos not in (-1,0) or not isinstance(value,ast.Call) or not isinstance(value.func,ast.Attribute) or value.func.attr not in ('split','rsplit'):continue
        yield ('last' if pos==-1 else 'first'),ast.unparse(node)[:200]

def classify(messages,mi):
    msg=messages[mi]
    cmd=actions(msg)
    following=messages[mi+1] if mi+1<len(messages) else None
    status,_=observed_feedback(following)
    out={'known':int(cmd is not None),'accepted':int(status in ('accepted_clean','accepted_warning')),
         'last':0,'first':0,'index_last':0,'index_first':0,'lex_last':0,'lex_first':0}
    examples=[]
    for c in cmd or []:
        for k,reg in [('index',INDEX),('lex',LITERAL)]:
            for ep in reg.findall(c):out[k+('_last' if '-' in ep else '_first')]+=1
        if not ('.split' in c or '.rsplit' in c):continue
        for b in scripts(c):
            for k,expr in extractions(b):
                out[k]+=1
                if len(examples)<6:examples.append([k,expr])
    return out,examples

def main():
    state(D.name,'running','score_blind_training_labels')
    h={}
    with (run_path('behavior-scale-all-draws-retrieval')/'corpus-labels.jsonl').open() as stream:
        for line in stream:
            r=json.loads(line);h[(r['published_row'],r['message_index'])]=(r['turn'],r['target_tokens'],r['window_tokens'])
    assert len(h)==19968
    hrows=[];trajectories=[];evidence=[];idx=0
    for item in get(run_path('assets')/'result.json')['dataset_files']:
        path=ROOT/item['path'];assert sha(path)==item['sha256']
        for batch in pq.ParquetFile(path).iter_batches(batch_size=16,columns=['conversations']):
            for messages in batch.column(0).to_pylist():
                counts=Counter()
                for mi,msg in enumerate(messages):
                    if msg['role']!='assistant':continue
                    facts,examples=classify(messages,mi)
                    counts.update({k:int(v>0) for k,v in facts.items()})
                    key=idx,mi
                    if key in h:
                        tid,length,window=h[key]
                        hrows.append(dict(facts,id=tid,row=idx,message=mi,length=length,window=window,examples=examples))
                    if examples:evidence.append({'row':idx,'message':mi,'examples':examples,'accepted':facts['accepted']})
                trajectories.append(dict(counts,id=idx,row=idx,turns=sum(m['role']=='assistant' for m in messages)));idx+=1
                if idx%300==0:progress(D.name,idx,9437,'score_blind_trajectory_labels')
    assert idx==9437 and len(hrows)==19968
    for name,rows in [('turn-labels',hrows),('trajectory-labels',trajectories),('code-examples',evidence)]:
        f=D/(name+'.jsonl');tmp=f.with_suffix('.tmp')
        with tmp.open('w') as out:
            for row in rows:out.write(json.dumps(row,ensure_ascii=False)+'\n')
        os.replace(tmp,f)
    put(D/'label-counts.json',{'turns':len(hrows),'trajectories':idx,'by_pool':{
        name:{k:sum(bool(r[k]) for r in rows) for k in ['last','first','index_last','index_first','lex_last','lex_first']}
        for name,rows in [('turn',hrows),('trajectory',trajectories)]},'note':'AST-confirmed Python direct split expression in submitted command; originals are never executed.'})
    state(D.name,'running','labels_ready_awaiting_score_comparison')

if __name__=='__main__':main()

