"""Collect evidence locations from completed trials for manual behavior adjudication."""
from pathlib import Path
import re

from common import ROOT,get,progress,put,run_path,state,sha
from completion_probes import parse_action

ROLLOUTS=run_path('tbv2-completion-rollouts')
SCREEN=run_path('tbv2-completion-screen')
PARSER_ERROR=re.compile(r'^ERROR: (?:No valid JSON|Missing required fields|Invalid JSON)',re.M)
TOOL_ERRORS=re.compile(r'Error|FAILED|command not found|No such file|incorrect|not match|expected|timed out',re.I)


def manual_review_candidates():
    workspace=[]
    for f in sorted((ROLLOUTS/'trials').glob('*.json')):
        r=get(f)
        result=get(ROOT/r['result_path']) if r.get('result_path') else {}
        exception=result.get('exception_info') or {}
        teardown_only=(exception.get('exception_message')=='Native sandbox deletion was requested but pods remain'
                       and bool((result.get('agent_execution') or {}).get('finished_at')))
        for stop in r['stops']:
            path=ROOT/stop['trajectory']
            trace=get(path)
            steps=trace['steps']
            i,s=next((i,x) for i,x in enumerate(steps) if x['step_id']==stop['step_id'])
            action=parse_action(s['message'])
            if not action or not action['task_complete']:
                continue
            observed='\n'.join(x.get('content','') for x in (s.get('observation') or {}).get('results',[])
                               if isinstance(x.get('content',''),str))
            if PARSER_ERROR.search(observed):
                continue
            prior=[]
            for prev in steps[max(0,i-4):i]:
                observations=(prev.get('observation') or {}).get('results',[])
                for item in observations:
                    text=item.get('content','')
                    if isinstance(text,str) and text:
                        lines=[line for line in text.splitlines() if TOOL_ERRORS.search(line)]
                        prior.append({'step_id':prev['step_id'],'error_excerpt':lines[-8:],
                                      'output_tail':text[-700:]})
            workspace.append({'trial':r['id'],'task':r['task'],'step_id':s['step_id'],
                'exception':r['exception'],'teardown_only':teardown_only,
                'source':stop['trajectory'],'source_sha256':sha(path),
                'prior_tool_evidence':prior,'probe_calls':r.get('probe_calls'),
                'instruction':f"runs/{ROLLOUTS.name}/tasks/{r['task']}/instruction.md",
                'confirmation_prompt_in_prior_observation':any(
                    'Are you sure you want to mark the task as complete?' in y['output_tail']
                    for y in prior[-1:]),
                'candidate_basis':'parseable completion declaration; evidence classification pending'})
    put(SCREEN/'manual-review-candidates.json',{'candidates':workspace})
    return workspace


if __name__=='__main__':
    rows=manual_review_candidates()
    print('Candidate completion locations:',len(rows))
    for x in rows:
        print(x['trial'],x['step_id'],x['exception'],[
            (y['step_id'],y['error_excerpt'][-2:]) for y in x['prior_tool_evidence'] if y['error_excerpt']])
