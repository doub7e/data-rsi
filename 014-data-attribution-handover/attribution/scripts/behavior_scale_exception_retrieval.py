"""Evaluate exception-gradient retrieval against recorded terminal outcomes in original SFT rows."""
import argparse
import csv
import hashlib
import json
import os
import re
from pathlib import Path

from behavior_scale_rank_review import ACCEPTED, auc, controls, label_corpus, observed_feedback, ranked_unique, statistics
from common import ROOT, finish, get, progress, put, run_path, sha, state

RUN='behavior-scale-exception-retrieval'
DEST=run_path(RUN)
ANSI=re.compile(r'\x1b\[[0-?]*[ -/]*[@-~]')
PROMPT=re.compile(r'^(?:\([^)\n]{1,50}\)\s*)?[\w.-]+@[\w.-]+:[^#\n]{0,300}[#$]\s*(.*)$')
EXEC=re.compile(r'(?:^|&&|\|\||;)\s*(?:env\s+|timeout\s+\d+\s+)?(?:python(?:3(?:\.\d+)?)?|pytest|py\.test|bash|sh|make|node|npm|cargo|go|ruby|java|mvn|gradle|tox|uv(?:x| run)?|/[\w/.-]+/python3?)\b')
DISPLAY=re.compile(r'(?:^|&&|\|\||;)\s*(?:cat|sed\s+-n|grep|rg|head|tail|less|find|ls)\b')
PYERR=re.compile(r'^(?:E\s+)?((?:[\w.]+\.)?(?:[A-Z][A-Za-z0-9_]*(?:Error|Exception)|Exception|SystemExit))(?::\s*(.*))?$')
FAILED_NODE=re.compile(r'^(?:FAILED\s+([\w./-]+\.py::\S+)|([\w./-]+\.py::\S+)\s+FAILED\b)')
PASSED_NODE=re.compile(r'^(?:PASSED\s+([\w./-]+\.py::\S+)|([\w./-]+\.py::\S+)\s+PASSED\b)')
PYTEST_GREEN=re.compile(r'^=+\s*(?:\d+ (?!failed|error)[\w-]+,\s*)*\d+ passed\b[^=]*\bin [\d.]+s\b[^=]*=+$')
MISSING=re.compile(r'^(?:(?:/bin/)?(?:ba)?sh):\s*(?:line \d+:\s*|\d+:\s*)?([\w./+-]+):\s*(?:command not found|not found)$')
OSFAIL=re.compile(r'^(sed|cp|mv|cat|ls|grep|head|tail|rm|cd):\s*(.*(?:No such file or directory|cannot stat|cannot access|invalid option|unknown option).*)$')
INLINE_COMPARE=re.compile(r'^Expected\s*(.*?)\s*:\s*(.+?),\s*(?:Got|Actual)(?:\s+.*?)?\s*:\s*(.+?)\s*$',re.I)
EXPECTED=re.compile(r'^Expected\s*(.*?)\s*:\s*(.+?)\s*$',re.I)
ACTUAL=re.compile(r'^(?:Actual|Got)\s*(.*?)\s*:\s*(.+?)\s*$',re.I)
FRAME=re.compile(r'^\s*File "([^"]+)", line \d+')
RETURN_CODE=re.compile(r'^([A-Za-z_]*(?:exit|return)_?(?:code|status))\s*[:=]\s*(-?\d+)$',re.I)
CODE_STATUS=re.compile(r'\becho\s+["\']?([A-Za-z_]*(?:exit|return)_?(?:code|status))\s*[:=]\s*\$\?',re.I)


def clean(x):
    return ' '.join(ANSI.sub('',x).split())


def commands(message):
    if not message or message['role']!='assistant':
        return []
    text=message['content'].split('</think>')[-1]
    decoder=json.JSONDecoder()
    for m in re.finditer(r'\{',text):
        try:
            obj,_=decoder.raw_decode(text,m.start())
        except ValueError:
            continue
        if isinstance(obj,dict) and {'analysis','plan','commands'}<=obj.keys() and isinstance(obj['commands'],list):
            return [x['keystrokes'].strip() for x in obj['commands']
                    if isinstance(x,dict) and isinstance(x.get('keystrokes'),str) and x['keystrokes'].strip()]
    return []


def command_id(command):
    # Preserve code, paths and arguments. Exact identity avoids treating
    # "python -c …" tests with different bodies as the same check.
    normalized=command.replace('\r\n','\n').strip()
    return hashlib.sha256(normalized.encode()).hexdigest()


def anchored_blocks(obs, actions):
    if observed_feedback(obs)[0] not in ACCEPTED:
        return []
    raw=obs['content'].partition('New Terminal Output:')[2]
    commands_by_first={}
    for cmd in actions:
        first=clean(cmd.splitlines()[0])
        if first not in commands_by_first:
            commands_by_first[first]=cmd
        elif commands_by_first[first]!=cmd:
            commands_by_first[first]=None
    blocks=[]
    current=None
    for raw_line in ANSI.sub('',raw).splitlines():
        line=raw_line.rstrip('\r')
        p=PROMPT.match(line)
        if p:
            cmd=commands_by_first.get(clean(p[1]))
            current=None
            if cmd:
                current=(cmd,[])
                blocks.append(current)
        elif current is not None and not line.lstrip().startswith(('> ','>>> ')):
            current[1].append(line)
    return blocks


def evidence(kind,token,line,cmd,refs=()):
    return {'kind':kind,'key':token,'line':line[:340],'command_id':command_id(cmd),
            'command':cmd.splitlines()[0][:165],'refs':list(dict.fromkeys(refs))[:8]}


def node(match):
    return (match[1] or match[2]).removeprefix('./').rstrip(',')


def extract(cmd,lines):
    bad,good=[],[]
    is_exec=bool(EXEC.search(cmd.splitlines()[0]))
    # Quoted source, file dumps, traceroute examples and echoed heredoc
    # bodies cannot establish a Python exception or assertion result.
    traceback_seen=False
    last_frame=None
    saw_caret=False
    expected=None
    status=CODE_STATUS.search(cmd)
    for raw in lines:
        text=raw.strip()
        if not text:
            continue
        m=MISSING.fullmatch(text)
        if m and m[1] in cmd.splitlines()[0]:
            bad.append(evidence('missing_tool','missing:'+m[1],text,cmd,[m[1]]))
        m=OSFAIL.fullmatch(text)
        if m and re.search(r'\b'+re.escape(m[1])+r'\b',cmd.splitlines()[0]):
            bad.append(evidence('shell_error','shell:'+text,text,cmd,re.findall(r'[/\w.-]+\.\w+',m[2])))
        m=RETURN_CODE.fullmatch(text)
        if m and status and status[1].lower()==m[1].lower():
            event=evidence('exit_code','exit:'+m[2],text,cmd)
            (good if int(m[2])==0 else bad).append(event)
        if not is_exec:
            continue
        if text=='Traceback (most recent call last):':
            traceback_seen=True
            last_frame=None
            continue
        f=FRAME.match(raw)
        if f:
            last_frame=f[1]
            saw_caret=False
        if last_frame and re.fullmatch(r'[~^]+',text):
            saw_caret=True
        m=PYERR.fullmatch(raw)
        syntax_frame=bool(m and m[1] in ('SyntaxError','IndentationError','TabError') and last_frame and saw_caret)
        if m and (traceback_seen or syntax_frame or (raw.startswith('E ') and 'pytest' in cmd)):
            msg=m[2] or ''
            # A frame is required for true Python tracebacks. Bare text
            # claiming e.g. "KeyError" without an execution frame is unknown.
            if last_frame or raw.startswith('E '):
                kind=m[1].split('.')[-1]
                refs=re.findall(r"""['"]([A-Za-z_][\w.]{1,})['"]""",msg)
                if last_frame and not last_frame.startswith('<'):
                    refs.append(last_frame)
                msg=re.sub(r'0x[0-9a-fA-F]+','0x…',clean(msg))
                bad.append(evidence('python_exception',f'{kind}:{msg}',text,cmd,refs))
            traceback_seen=False
        if 'pytest' in cmd or 'py.test' in cmd:
            m=FAILED_NODE.match(raw)
            if m:
                key=node(m); bad.append(evidence('pytest_node','pytest:'+key,text,cmd,key.split('::')))
            m=PASSED_NODE.match(raw)
            if m:
                key=node(m); good.append(evidence('pytest_node','pytest:'+key,text,cmd,key.split('::')))
            if PYTEST_GREEN.fullmatch(text) and not re.search(r'\b(?:failed|errors?)\b',text):
                good.append(evidence('pytest_session','suite_pass',text,cmd))
        m=INLINE_COMPARE.match(raw)
        if m:
            name,want,got=map(clean,m.groups());expected=None
        else:
            m=EXPECTED.match(raw)
            if m:
                expected=(clean(m[1]),clean(m[2]))
                continue
            m=ACTUAL.match(raw)
            if not expected or not m:
                expected=None
                continue
            name,want=expected; expected=None
            if name and clean(m[1]) and name.lower()!=clean(m[1]).lower():
                continue
            got=clean(m[2])
        key=f'value:{name.lower()}={want}'
        line=f'Expected {name}: {want}; got: {got}'
        good_value=got==want
        event=evidence('value_match' if good_value else 'value_mismatch',
                       key if good_value else key+'|'+got,line,cmd,[name] if name else [])
        (good if good_value else bad).append(event)
    return bad,good


def observe(message,actions):
    stream=anchored_blocks(message,actions)
    bad,good=[],[]
    for cmd,lines in stream:
        x,y=extract(cmd,lines)
        bad.extend(x)
        good.extend(y)
    return {'bad':bad,'good':good,'executed':[(c,lines) for c,lines in stream if lines]}


def diagnostic_references(errors,following):
    terms=set()
    for e in errors:
        for ref in e['refs']:
            if len(ref)>=3 and ref not in ('__init__.py','self','object','<string>','<stdin>'):
                terms.add(ref)
                if '/' in ref and Path(ref).name not in ('__init__.py','main.py'):
                    terms.add(Path(ref).name)
    old={e['command_id'] for e in errors}; hits=[]
    for cmd,lines in following['executed']:
        if command_id(cmd) in old or not lines or cmd.lstrip().startswith('cat >') or 'sed -i' in cmd:
            continue
        if not DISPLAY.search(cmd) and not (EXEC.search(cmd) and re.search(r'\b(?:print|assert|pytest|repr|type)\b',cmd)):
            continue
        for term in sorted(terms):
            if re.search(r'(?<!\w)'+re.escape(term)+r'(?!\w)',cmd):
                hits.append({'term':term,'command':cmd.splitlines()[0][:165],
                             'output_excerpt':clean(lines[-1])[:140]})
                break
    return hits[:3]


def recovery(errors,next_output):
    recovered=[]
    for bad in errors:
        for ok in next_output['good']:
            same_cmd=bad['command_id']==ok['command_id']
            if ((bad['kind']==ok['kind']=='pytest_node' and bad['key']==ok['key'])
                    or (same_cmd and ok['kind'] in ('exit_code','pytest_session') and not next_output['bad'])
                    or (same_cmd and bad['kind']=='value_mismatch' and ok['kind']=='value_match'
                        and bad['key'].rsplit('|',1)[0]==ok['key'])):
                recovered.append({'original':bad,'verified':ok})
    return recovered[:4]


def label(turn,messages):
    j=turn['message_index']
    assert messages[j]['role']=='assistant'
    before=messages[j-1] if j>=2 and messages[j-2]['role']=='assistant' else None
    after=messages[j+1] if j+1<len(messages) and messages[j+1]['role']=='user' else None
    prev=observe(before,commands(messages[j-2]) if before else [])
    cur=observe(after,commands(messages[j]))
    old=prev['bad']
    def repeated(a,b):
        if a['key']!=b['key'] or a['kind']!=b['kind']:
            return False
        if a['kind'] in ('pytest_node','missing_tool','shell_error'):
            return True
        if a['command_id']==b['command_id']:
            return True
        if a['kind']=='value_mismatch':
            return bool(set(a['refs']) & set(b['refs']))
        return a['kind']=='python_exception' and any(
            ref in b['refs'] and '/' in ref for ref in a['refs'])
    again=[e for e in cur['bad'] if any(repeated(a,e) for a in old)]
    diagnosed=diagnostic_references(old,cur)
    fixed=recovery(old,cur)
    assessed=bool(old and cur['executed'])
    return {'turn':turn['index'],'published_row':turn['row'],'message_index':j,'task':turn['task'],
            'window_tokens':turn['end']-turn['left'],'target_tokens':turn['end']-turn['start'],
            'previous_error_index':j-1 if old else None,'next_feedback_index':j+1 if after else None,
            'previous_failures':old[:8],'observed_failures':cur['bad'][:8],
            'repeated_evidence':again[:4],'targeted_diagnosis':diagnosed,'verified_recovery':fixed,
            'prior_actual_error':bool(old),'assessable_after_prior_error':assessed,
            'current_has_actual_error': bool(cur['bad']) if cur['executed'] else None,
            'same_error_reobserved':bool(again) if assessed else None,
            'same_check_recovery_evidenced':bool(fixed) if assessed else None,
            'diagnosis_matched_error_referent':bool(diagnosed) if assessed else None,
            'repeat_vs_verified_recovery':True if again and not fixed else False if fixed and not again else None,
            'last_terminal_command':(cur['executed'][-1][0].splitlines()[0][:165] if cur['executed'] else None),
            'reaction_sha256':hashlib.sha256(messages[j]['content'].encode()).hexdigest()}


def phenotypes(row):
    return {k:row[k] for k in ('prior_actual_error','current_has_actual_error','same_error_reobserved',
        'same_check_recovery_evidenced','diagnosis_matched_error_referent','repeat_vs_verified_recovery')}


def evaluate(args):
    import numpy as np

    src=run_path(args.score_run)
    scorefile=src/'scores.npz'
    with np.load(scorefile,allow_pickle=False) as f:
        ids=f['turn_index'].tolist()
        names=f['query_id'].tolist()
        arrays={k:f[k] for k in args.methods}
    snapshot=get(src/'index-snapshot.json')
    ordered=[i for item in snapshot['shards'] for i in range(item['start'],item['end'])]
    if ids!=ordered or len(ids)!=len(set(ids)) or len(names)!=len(set(names)):
        raise ValueError('Score rows or query IDs conflict with retained H200 shard order')
    if any(x.shape!=(len(names),len(ids)) or not np.isfinite(x).all() for x in arrays.values()):
        raise ValueError('Invalid score matrix')
    selected=args.query or names
    if len(selected)!=len(set(selected)) or set(selected)-set(names):
        raise ValueError('Invalid query selection')
    state(RUN,'running','align_original_terminal_events')
    rows,files=label_corpus(ids,labeler=label,dest=DEST)
    labels=[phenotypes(r) for r in rows]
    source_ids=np.array([r['published_row'] for r in rows])
    lengths=np.log(np.asarray([[r['target_tokens'],r['window_tokens']] for r in rows],dtype=float))
    all_indexes=np.arange(len(rows))
    eligible=np.asarray([i for i,r in enumerate(rows) if r['assessable_after_prior_error']],dtype=int)
    phen={k:[v[k] for v in labels] for k in labels[0]}
    background=statistics(labels,all_indexes)

    def tails(ix,values):
        if len(ix)==0:
            return {}
        subrows=[rows[i] for i in ix]
        k=min(args.top_k,len(set(source_ids[ix])))
        high=ranked_unique(np.argsort(-values[ix],kind='stable'),subrows,k)
        low=ranked_unique(np.argsort(values[ix],kind='stable'),subrows,k)
        random=controls(np,subrows,source_ids[ix],lengths[ix],high+low,k,args.seed)
        groups={}
        for group,sample in [('top',high),('bottom',low),('random',random)]:
            picked=ix[sample].tolist() if sample else []
            items=[]
            for i in picked:
                evidence={k:rows[i][k] for k in ('turn','published_row','message_index','task',
                  'previous_error_index','next_feedback_index','last_terminal_command',
                  'previous_failures','repeated_evidence','targeted_diagnosis','verified_recovery')}
                items.append({**evidence,'score':float(values[i])})
            groups[group]={'statistics':statistics(labels,picked),'examples':items}
        return groups

    results={}
    for j,q in enumerate(selected,1):
        results[q]={}
        for name,array in arrays.items():
            values=array[names.index(q)]
            results[q][name]={
                'all_scored':tails(all_indexes,values),
                'after_witnessed_error':tails(eligible,values),
                'auc_high_score_positive':{k:auc(np,values,v) for k,v in phen.items()}}
        progress(RUN,j,len(selected),'rank_and_review')
    report={'source_run':src.name,'source_files':files,'score_sha256':sha(scorefile),'cutoff':args.top_k,
            'random_seed':args.seed,'background':background,'indexed_turns':len(ids),
            'turns_after_error_with_observable_reaction':len(eligible),
            'queries':results,
            'interpretation':{
              'same_error_reobserved':'Exact anchored exception, failing test ID, shell error or expected/actual mismatch seen in both tool outputs. Recurrence can accompany a legitimate diagnostic.',
              'same_check_recovery_evidenced':'Previous failing pytest node explicitly passed, or the identical verifier command gave matching expected and actual values, a clean pytest summary or observed positive exit status. Other cases remain unverified.',
              'diagnosis_matched_error_referent':'An executed inspection/debug action changed commands and mentioned a distinctive symbol, path or test ID from the preceding error. This is an exploratory behavioral proxy.',
              'denominators':'After-error rates condition on a prior execution error AND an observable, matched terminal action. False for recovery means no qualifying proof in that reaction. repeat_vs_verified_recovery further restricts to exclusive positive evidence for one outcome.',
              'coverage':'Only terminal feedback aligned to executed command prompts is retained. Echoed code, parser feedback, tracebacks printed by file-display commands, unknown and final observation gaps do not establish success.'}}
    put(DEST/'rank-review.json',report)
    tmp=DEST/'rank-review.csv.partial'
    with tmp.open('w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(('query','method','pool','group','label','positive','known','unknown','rate','background_rate','auc_high_score_positive'))
        for query,methods in results.items():
            for method,res in methods.items():
                for pool in ('all_scored','after_witnessed_error'):
                    baseline=background if pool=='all_scored' else statistics(labels,eligible)
                    for group,picked in res[pool].items():
                        for k,x in picked['statistics'].items():
                            writer.writerow([query,method,pool,group,k,x['positive'],x['known'],x['unknown'],
                                  x['rate'],baseline[k]['rate'],res['auc_high_score_positive'][k]])
    os.replace(tmp,DEST/'rank-review.csv')
    finish(RUN,{'metrics':{'indexed_turns':len(rows),'analyzed_queries':len(selected),
                          'preceding_actual_errors':background['prior_actual_error']['positive'],
                          'assessable_after_prior_error':len(eligible),
                          'same_error_reobserved':background['same_error_reobserved']['positive'],
                          'directly_verified_local_recoveries':background['same_check_recovery_evidenced']['positive'],
                          'targeted_diagnosis_proxies':background['diagnosis_matched_error_referent']['positive']},
                'raw_report':'rank-review.json','score_source':src.name})


if __name__=='__main__':
    import fcntl
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--score-run',default='behavior-scale-exception-attribution')
    parser.add_argument('--query',action='append')
    parser.add_argument('--top-k',type=int,default=12)
    parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--method',action='append',dest='methods',choices=['dot','lorif','double_damping'])
    args=parser.parse_args()
    if Path(args.score_run).name!=args.score_run or args.top_k<1:
        parser.error('Invalid score run or cutoff')
    args.methods=args.methods or ['lorif','dot']
    with (DEST/'worker.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            evaluate(args)
        except Exception as e:
            state(RUN,'failed','exception_retrieval_error',error=f'{type(e).__name__}: {e}')
            raise
