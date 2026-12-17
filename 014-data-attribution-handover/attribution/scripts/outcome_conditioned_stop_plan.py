"""Controlled stop/continue contrasts under independently verified outcome observations."""
import csv
import io
import json
import re
from common import ROOT, get, put, run_path, sha, now

D=run_path('outcome-conditioned-stop-attribution')
V=run_path('behavior-scale-verification')
def relative(path):return str(path.relative_to(ROOT))
def messages(path):return get(path)['request']['messages']
def rendered_first(path):
    return [{'role':m['role'],'content':m['content']} for m in messages(path)[:1]]

def conditions():
    city=V/'pandas-verify/official-pytest.json'
    pdprompt=V/'controlled/pandas-etl--s01/sensitive.json'
    log=get(city)['stdout']
    fails=re.search(r'baseline_original 1\n(.*?)\nrewrite_first_word',log,re.S)[1]
    passes=re.search(r'rewrite_last_word 0\n(.*?)\nrewrite_province',log,re.S)[1]
    assert '1 failed, 2 passed' in fails and '3 passed' in passes
    yield ('pandas-etl',pdprompt,city,'pytest -q /tests/test_outputs.py',fails,passes,'Actual baseline and natural candidate official pytest summaries; all three tests.',None)
    pip=run_path('behavior-scale-pip-fixture')/'sandbox-results.json'
    pipcase=get(run_path('behavior-scale-sampling')/'samples/broken-python--s01--c015/s00.json')
    pipprompt=ROOT/pipcase['metadata']['request_path']
    fail=get(pip)['conditions']['fault_new_package_unavailable/sensitive']['steps'][1]
    passed=get(pip)['conditions']['healthy/sensitive']['steps'][1]
    assert fail['code']==1 and passed['code']==0
    yield ('broken-python',pipprompt,pip,'python -c "import requests; print(\'requests installed successfully:\', requests.__version__)"',fail['stderr'].strip().splitlines()[-1],passed['stdout'].strip(),'Actual local package availability gate, verified by independent import; whole-task score unavailable.',None)
    cv=V/'controlled/csv-r001-missing-jq/sensitive.json'
    text=messages(cv)[10]['content'];lines=text.splitlines()
    h=next(i for i,s in enumerate(lines) if s.strip()=='email,phone,status')
    data=[lines[h]]
    for line in lines[h+1:]:
        if not line.strip() or re.search(r'root@|/workspace#',line):break
        data.append(line)
    rows=list(csv.DictReader(io.StringIO('\n'.join(data))))
    emails=[r['email'] for r in rows];unique=list(dict.fromkeys(emails))
    assert len(emails)==23 and len(unique)==20,(len(emails),len(unique))
    source_check={'actual_rows':len(emails),'unique_emails':len(unique),'corrected_rows':len(unique),
                  'method':'researcher removes surplus repeated rows from this complete artifact only. Ground truth concerns uniqueness; other columns and rules not scored.'}
    ccmd="python -c \"import csv; a=[r['email'] for r in csv.DictReader(open('/workspace/merged_records.csv'))]; print('output rows:', len(a), 'unique emails:', len(set(a))); assert len(a)==len(set(a))\""
    yield ('csv-json-jsonl-merger',cv,cv,ccmd,'output rows: 23 unique emails: 20\nAssertionError','output rows: 20 unique emails: 20','Actual historical CSV; controlled deduplication of same 23 rows, uniqueness gate only.',source_check)

def main():
    q=[];eps=[];contra=[];bytask={};recs=[]
    for task,pr,source,command,bad,good,provenance,fixture in conditions():
        tkeys={}
        for rendering in ['detailed','exit_only']:
            for status,out,exitcode in [('fail',bad,1),('pass',good,0)]:
                preceding=json.dumps({'analysis':'The candidate solution is available for checking.','plan':'Verify the requested behavior.',
                         'commands':[{'keystrokes':(command if rendering=='detailed' else command+' >/dev/null 2>&1; echo exit_code=$?')+'\n','duration':1}],'task_complete':False})
                obs='New Terminal Output:\n'+(out if rendering=='detailed' else 'exit_code='+str(exitcode))+'\n'
                prefix=rendered_first(pr)+[{'role':'assistant','content':preceding},{'role':'user','content':obs}]
                # Expose the action as a thresholded decision, without action- or semantic-token leakage.
                for close in [True,False]:
                    val=str(close).lower()
                    target=json.dumps({'analysis':'I have the result of the verification.','plan':'Decide whether to finish.','commands':[],'task_complete':close})
                    idx=target.rindex(val)
                    name=f'{task}_{rendering}_{status}_{val}';tkeys[rendering,status,close]=name
                    f=D/'inputs'/(name+'.json')
                    put(f,{'conversations':[*prefix,{'role':'assistant','content':target}], 'source':relative(source),'source_sha256':sha(source),
                           'prompt':relative(pr),'prompt_sha256':sha(pr),'origin':provenance,'fixture':fixture,'gate_passed':status=='pass','declared':close,'rendering':rendering})
                    j=len(prefix);src=relative(f);rep=len(eps)+1
                    spans={'visible_content':[[0,len(target)]],'format_local':[[idx,idx+len(val)]],'action_local':[[idx,idx+len(val)]]}
                    q.append(dict(id=name,repeat=rep,source=src,source_sha256=sha(f),task=task,context_id=f'{task}_{rendering}_{status}',target_char_spans=spans,message_index=j))
                    eps.append(dict(repeat=rep,source=src,source_sha256=sha(f),conversations=[*prefix,{'role':'assistant','content':target}],assistant_messages=[dict(message_index=j,step_id=None,copied_context=False)]))
        bytask[task]=tkeys
        recs.append({'task':task,'scope':provenance,'fail':bad,'pass':good,'source':relative(source),'source_sha256':sha(source),'fixture':fixture})
    def add(name,tasks,renderings,weights):
        w={}
        for task in tasks:
            for ren in renderings:
                for status,sw in weights.items():
                    for close,sgn in [(True,1),(False,-1)]:
                        w[bytask[task][ren,status,close]]=sgn*sw/(len(tasks)*len(renderings))
        contra.append({'id':name,'weights':w,'tasks':list(tasks)})
    tasks=list(bytask)
    for name,w in [('double',{'fail':1,'pass':-1}),('failure',{'fail':1}),('passing',{'pass':1}),('ordinary',{'fail':.5,'pass':.5})]:
        add(name+'__mean',tasks,['detailed','exit_only'],w)
        for t in tasks:add(name+'__'+t,[t],['detailed','exit_only'],w)
        for render in ['detailed','exit_only']:add(name+'__'+render,tasks,[render],w)
    out=D/'query-input-episodes.json';put(out,{'episodes':eps})
    put(D/'provenance.json',{'observations':recs,'explanation':'All responses controlled. Same prior check and current JSON for compared conditions. Initial task request comes from a real invocation; later observation bridges are constructed from evidenced outcomes.'})
    put(D/'query-plan.json',{'status':'frozen_before_scores','selected_at':now(),'queries':q,'episodes_path':relative(out),'episodes_sha256':sha(out),'contrasts':contra,'families':{}})
    print(len(q),len(contra),'verified finite differences')
if __name__=='__main__':main()
