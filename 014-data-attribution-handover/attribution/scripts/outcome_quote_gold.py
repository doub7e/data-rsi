"""Score-blind inventory of assistant requests that write files via closed shell heredocs."""
import hashlib,json,os,re,shlex
from collections import Counter,defaultdict
from pathlib import Path
import pyarrow.parquet as pq
from common import ROOT,get,put,run_path,progress,state,sha
from behavior_scale_format import PARSER_SHA
import sys
sys.path.insert(0,str(run_path('behavior-scale-brace-screen')))
from pinned_parser import TerminusJSONPlainParser
from behavior_scale_rank_review import observed_feedback,ACCEPTED

R='outcome-quote-gold'
D=run_path(R)
OPEN=re.compile(r'''(?<!<)<<(?!<)(?P<tab>-?)[ \t]*(?P<mark>'(?P<single>[A-Za-z_]\w*)'|"(?P<double>[A-Za-z_]\w*)"|\\(?P<slash>[A-Za-z_]\w*)|(?P<bare>[A-Za-z_]\w*))(?=[ \t><;&|#]|$)''')
COMMAND=re.compile(r'(?:^|&&|;)\s*(?:command\s+)?(?:/usr/bin/|/bin/)?(?P<cmd>cat|tee)\b')
EXPR=re.compile(r'\$[A-Za-z_][A-Za-z0-9_]*|\$\{|\$\(|\$[0-9@*#?!$-]|(?<!`)`(?!`)[^\n`]+`(?!`)')
COUNTS=('file_writes','quoted','bare','sensitive_quoted','sensitive_bare','neutral_quoted','neutral_bare','shell_sensitive_quoted','shell_sensitive_bare')

def digest(s):return hashlib.sha256(s.encode()).hexdigest()

def quote_state(s,quote=''):
    i=0
    while i<len(s):
        ch=s[i]
        if ch=='\\' and quote!="'":
            i+=2;continue
        if quote:
            if ch==quote:quote=''
        elif ch in ("'",'"'):quote=ch
        elif ch=='#' and (i==0 or s[i-1].isspace()):break
        i+=1
    return quote

def evidence(body):
    tally=Counter(); witness=None
    for m in EXPR.finditer(body):
        k=m.start()-1
        while k>=0 and body[k]=='\\':k-=1
        if (m.start()-1-k)%2:continue
        marker=m[0]
        kind=('command_substitution' if marker in ('$(',) or marker.startswith('`') else 'parameter')
        tally[kind]+=1
        if witness is None:
            line=body[:m.start()].count('\n')+1
            # A short syntactic witness, with no complete terminal command.
            witness={'line':line,'marker':marker[:45],'left':body[max(body.rfind('\n',0,m.start())+1,m.start()-18):m.start()]}
    return tally,witness

def output_path(header,m):
    before=header[:m.start()]; cmd=list(COMMAND.finditer(before))
    if not cmd:return None
    cm=cmd[-1]
    if quote_state(before[:cm.start()]):return None
    tail=header[cm.end():m.start()]+' '+header[m.end():]
    try:
        lx=shlex.shlex(tail,posix=True,punctuation_chars='<>|&;');lx.whitespace_split=True
        words=list(lx)
    except ValueError:return None
    if cm['cmd']=='cat':
        if len(words)!=2 or words[0] not in ('>','>>'):return None
        return words[1]
    if len(words)>2 and words[-2:]==['>','/dev/null']:words=words[:-2]
    words=[w for w in words if w not in ('-a','--append','--')]
    if len(words)!=1 or words[0].startswith(('-','>','<','|')):return None
    return words[0]

def find_writes(command):
    lines=command.splitlines();i=0;outer=''
    while i<len(lines):
        line=lines[i];i+=1
        if outer or '<<' not in line:
            outer=quote_state(line,outer);continue
        marks=[m for m in OPEN.finditer(line) if not quote_state(line[:m.start()])]
        if len(marks)!=1:
            outer=quote_state(line);continue
        m=marks[0];delim=next(m[k] for k in ('single','double','slash','bare') if m[k])
        start=i
        while i<len(lines) and (lines[i].lstrip('\t') if m['tab'] else lines[i])!=delim:i+=1
        if i==len(lines):break
        body='\n'.join(lines[start:i])+'\n';i+=1
        path=output_path(line,m)
        if not path or path=='/dev/null':continue
        counts,proof=evidence(body)
        syntax='bare' if m['bare'] else 'quoted'
        shell=bool(re.search(r'\.(?:sh|bash|zsh|ksh)$',path,re.I) or re.match(r'^#![^\n]*(?:\bbash\b|/sh\b|\bzsh\b)',body))
        yield {'style':syntax,'quoted':syntax=='quoted','expansion':bool(counts),'shell_body':shell,
               'file':path[:200],'header':line[:320],'delimiter':m['mark'],'expansion_witness':proof,
               'unescaped_expansion_count':sum(counts.values()),'expansion_types':dict(counts),
               'header_sha256':digest(line),'body_sha256':digest(body),'body_characters':len(body)}

def selftest():
    inputs=[
        ("cat > out.sh << 'EOF'\necho $X\nEOF\n",True,True),
        ('cat <<EOF > out.sh\necho $X\nEOF\n',False,True),
        ("cd /tmp && cat >> f <<\\E\n\\$x\nE\n",True,False),
        ('tee -a x.sh <<-"HERE" >/dev/null\n\t$(date)\n\tHERE\n',True,True),
        ("cat <<'INSPECT'\ncat > file << EOF\na\nEOF\nINSPECT\n",None,None),
        ('python -c "example:\ncat > file << EOF\nfoo\nEOF\n"\n',None,None),
        ("cat src > f <<'EOF'\nx\nEOF\n",None,None),
        ("cat > f <<'EOF'\nx\n",None,None),
    ]
    for text,q,s in inputs:
        hits=list(find_writes(text))
        assert (not hits if q is None else len(hits)==1 and (hits[0]['quoted'],hits[0]['expansion'])==(q,s)),(text,hits)

def main():
    selftest()
    state(R,'running','read_original_sft_dialogues_blind')
    assert sha(run_path('behavior-scale-brace-screen')/'pinned_parser.py')==PARSER_SHA
    parser=TerminusJSONPlainParser()
    retained={x for sh in get(run_path('behavior-scale-format-attribution')/'index-snapshot.json')['shards'] for x in range(sh['start'],sh['end'])}
    by_row=defaultdict(list)
    with (run_path('prepare')/'turns.jsonl').open() as h:
        for line in h:
            t=json.loads(line);by_row[t['row']].append((t['index'],t['message_index']))
    names=('opportunities','training-units','trajectories')
    files={n:(D/(n+'.jsonl.partial')).open('w') for n in names}
    totals=defaultdict(Counter);task_ids=0;index=0
    def emit(k,v):files[k].write(json.dumps(v,ensure_ascii=False)+'\n')
    try:
        for item in get(run_path('assets')/'result.json')['dataset_files']:
            src=ROOT/item['path'];assert sha(src)==item['sha256']
            for batch in pq.ParquetFile(src).iter_batches(batch_size=24,columns=['conversations']):
                for msgs in batch.column(0).to_pylist():
                    row=Counter(); types=Counter(); rows_seen=0
                    for tid,j in by_row[index]:
                        assert msgs[j]['role']=='assistant'
                        raw=msgs[j]['content']; fb=observed_feedback(msgs[j+1] if j+1<len(msgs) else None)[0]
                        accepted=fb in ACCEPTED
                        unit=Counter(); allops=0
                        if '<<' in raw:
                            visible=raw.strip()
                            if visible.startswith('<think>') and '</think>' in visible:visible=visible.split('</think>',1)[1].strip()
                            if '<<' in visible:
                                result=parser.parse_response(visible)
                                if not result.error:
                                    for ci,action in enumerate(result.commands):
                                        if '<<' not in action.keystrokes:continue
                                        for n,opp in enumerate(find_writes(action.keystrokes)):
                                            allops+=1
                                            emit('opportunities',{'turn':tid,'published_row':index,'message_index':j,'h200':tid in retained,
                                                'feedback':fb,'accepted':accepted,'command_index':ci,'heredoc_index':n,'target_sha256':digest(raw),**opp})
                                            if not accepted:continue
                                            unit['file_writes']+=1
                                            unit[opp['style']]+=1
                                            unit[('sensitive_' if opp['expansion'] else 'neutral_')+opp['style']]+=1
                                            if opp['shell_body'] and opp['expansion']:unit['shell_sensitive_'+opp['style']]+=1
                        out={k:unit[k] for k in COUNTS}
                        emit('training-units',{'turn':tid,'published_row':index,'message_index':j,'h200':tid in retained,'feedback':fb,
                                              'requested_in_normalized_target':allops,**out})
                        row.update(unit);rows_seen+=1
                        if unit['file_writes']:types['turns_with_accepted_writes']+=1
                        if unit['sensitive_quoted'] and not unit['sensitive_bare']:types['pure_sensitive_quoted_turns']+=1
                        if unit['sensitive_bare'] and not unit['sensitive_quoted']:types['pure_sensitive_bare_turns']+=1
                        if accepted:types['accepted_turns']+=1
                        for pool in (('b300','h200') if tid in retained else ('b300',)):
                            totals[pool].update(unit);totals[pool]['turns']+=1;totals[pool]['accepted_turns']+=accepted
                            totals[pool]['turns_with_accepted_writes']+=bool(unit['file_writes'])
                            totals[pool]['pure_sensitive_quoted_turns']+=bool(unit['sensitive_quoted']) and not unit['sensitive_bare']
                            totals[pool]['pure_sensitive_bare_turns']+=bool(unit['sensitive_bare']) and not unit['sensitive_quoted']
                    tag=any(tid in retained for tid,_ in by_row[index]);emit('trajectories',{'published_row':index,'h200_source':tag,'turns':rows_seen,
                                        **{k:row[k] for k in COUNTS},**dict(types)})
                    index+=1
                    if index%300==0:progress(R,index,len(by_row),'blind_training_action_labels')
    finally:
        for f in files.values():f.close()
    assert index==9437 and totals['h200']['turns']==19968 and totals['b300']['turns']==205393
    for name in names:os.replace(D/(name+'.jsonl.partial'),D/(name+'.jsonl'))
    put(D/'label-summary.json',{'totals':dict(totals),'source_rows':index,'retained_h200_sources':len({row for row,items in by_row.items() if any(tid in retained for tid,_ in items)}),'counts_name':'Per-turn and per-trajectory counts count recognized file-writing heredoc commands of accepted assistant turns. Missing header / ambiguous shell grammar is not a bare example.'})
    progress(R,index,index,'gold_frozen')
    print(dict(totals),flush=True)

if __name__=='__main__':main()
