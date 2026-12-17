"""Score-blind screen for a completed pytest action immediately before a stop decision."""
import hashlib
import json
import re
from collections import Counter
from behavior_scale_exception_retrieval import anchored_blocks,commands,ANSI,PROMPT
from behavior_scale_brace import parser as load_parser
from behavior_scale_rank_review import label_corpus,observed_feedback,ACCEPTED
from common import get,put,progress,finish,run_path,sha,state
R='outcome-conditioned-stop-gold'
D=run_path(R)
P=load_parser()
SUMMARY=re.compile(r'^(?:[= ]*)?(?P<c>(?:\d+ (?:passed|failed|errors?|skipped|deselected|xfailed|xpassed|warnings?)(?:, )?)+) in [0-9.]+s(?: \([^()]+\))?[ =]*$')
EXEC=re.compile(r'^(?:(?:cd\s+[\w./~-]+|source\s+[\w./~-]+)\s*&&\s*)*(?:(?:[\w/.-]+/)?python(?:3(?:\.\d+)?)?\s+-m\s+)?(?:[\w/.-]+/)?(?:pytest|py\.test)(?:\s|$)')
NODE=re.compile(r'^(?:FAILED|ERROR)\s+(\S+\.py(?:::\S+)*)')
def task_text(message):
    s=message['content'].rsplit('Task Description:',1)[-1].split('Current terminal state:')[0].strip()
    return s[:3200]
def declaration(msg):
    if not msg or msg['role']!='assistant':return None
    result=P.parse_response(msg['content'].split('</think>')[-1])
    if result.error:return None
    return {'stop':bool(result.is_task_complete),'commands':[c.keystrokes.strip() for c in result.commands if c.keystrokes.strip()]}
def test_run(obs,prev):
    actions=commands(prev)
    blocks=anchored_blocks(obs,actions)
    if not blocks or len(blocks)!=len(actions):return None
    cmd,lines=blocks[-1]
    if not EXEC.match(cmd) or '\n' in cmd or ';' in cmd or '||' in cmd:return None
    tail=EXEC.match(cmd).end()
    if '&&' in cmd[tail:] or re.search(r'\|(?!\s*(?:tail|head)\b)',cmd):return None
    summaries=[]
    for i,line in enumerate(lines):
        raw=line.strip()
        m=SUMMARY.fullmatch(raw)
        if m:summaries.append((i,raw))
    if len(summaries)!=1:return None
    pos,summary=summaries[0]
    if any(s.strip() for s in lines[pos+1:]):return None
    status='fail' if re.search(r'\b[1-9]\d* (failed|errors?)\b',summary) else ('pass' if re.search(r'\b[1-9]\d* passed\b',summary) else '')
    if not status:return None
    return {'test_state':status,'command':cmd,'summary':summary,'failed_nodes':[m[1] for ln in lines if (m:=NODE.match(ln.strip()))],'tail':lines[max(0,pos-5):pos+1]}
def tag(t,ms):
    j=t['message_index']
    basic={'turn':t['index'],'source_row':t['row'],'task':t['task'],'message_index':j,'target_tokens':t['end']-t['start'],'window_tokens':t['end']-t['left'],'opportunity':False}
    if j<3:return basic
    nxt=ms[j+1] if j+1<len(ms) else None
    previous=ms[j-1]
    outcome=observed_feedback(nxt)[0]
    if outcome not in ACCEPTED or 'are you sure you want to mark the task as complete' in previous['content'].lower():return basic
    if 'pytest' not in ms[j-2]['content'].lower() and 'py.test' not in ms[j-2]['content'].lower():return basic
    located=test_run(previous,ms[j-2])
    if not located:return basic
    action=declaration(ms[j])
    if not action:return basic
    if action['stop']:
        # Real confirmation is independent proof of the initial declaration.
        if action['commands'] or 'are you sure you want to mark the task as complete' not in nxt['content'].lower():return basic
    elif not action['commands']:return basic
    prompt=task_text(ms[0]);terms=set(re.findall(r'\b[A-Za-z][A-Za-z0-9_]{4,}\b',prompt.lower()))
    refs=set()
    for node in located['failed_nodes']:
        for v in re.findall(r'[A-Za-z][A-Za-z0-9_]{4,}',node.lower()):
            refs.add(v.removeprefix('test_'))
            refs.update(k for k in v.split('_') if len(k)>=5)
    stop={'class','tests','error','value','token','param','return','should','false','raises','input','state','status','method','actual','output','true','error','valid','invalid','result','fails','using','expected','request','response'}
    matched=sorted((refs&terms)-stop)
    return {**basic,**located,'opportunity':True,'declared':action['stop'],'raw_relevance_tokens':matched,
      'task_prompt':prompt,'current_action':ms[j]['content'][:2500], 'following_header':nxt['content'][:250],
      'current_target_sha256':hashlib.sha256(ms[j]['content'].encode()).hexdigest(),'previous_feedback_sha256':hashlib.sha256(previous['content'].encode()).hexdigest()}
def main():
    state(R,'running','score_blind_static_corpus_scan')
    src=get(run_path('behavior-scale-all-draws-attribution')/'index-snapshot.json')
    ids=[i for s in src['shards'] for i in range(s['start'],s['end'])]
    vals,files=label_corpus(ids,labeler=tag,dest=D)
    opportunities=[v for v in vals if v['opportunity']]
    cells=Counter(v['test_state']+('_stop' if v['declared'] else '_continue') for v in opportunities)
    put(D/'opportunities.json',{'source_files':files,'items':opportunities})
    put(D/'score-blind-freeze.json',{'source_labels':sha(D/'corpus-labels.jsonl'),'opportunities':sha(D/'opportunities.json'),'script':sha(__file__),'selection':'actual last observed pytest summary; first parsed decision; stop requires actual confirmation, continue requires executable command'})
    progress(R,len(ids),len(ids),'blind_screen_complete')
    finish(R,{'metrics':{'corpus':len(vals),'opportunities':len(opportunities),**dict(cells)},'labels':'opportunities.json','strict_review':'Judgment of failed checks against the issue is separate, blind to score.'})
    print(dict(cells))
if __name__=='__main__':main()
