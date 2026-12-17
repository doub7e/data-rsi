"""Freeze verified, same-prefix semantic queries from archived natural draws and explicit controls."""
import csv
import io
import json
import re
from collections import Counter
from pathlib import Path

from common import CONFIG, ROOT, get, now, put, run_path, sha, state
from behavior_scale_build_plan import family_contrasts, target_render
from behavior_scale_format import PARSER_SHA, classify_response, context_hash, load_parser

AUDIT=run_path('behavior-scale-verification')
DEST=run_path('behavior-scale-verification-attribution')
RAW=run_path('tbv2-completion-rollouts')
PANDAS='pandas-etl--s01'
IRIS='iris-s03-missing-id-header'
CSV='csv-r001-missing-jq'
PIP='broken-python--s01--c015'
PARSER=load_parser()


def stored(run,ctx,i):
    return run_path(run)/'samples'/ctx/f's{i:02d}.json'


def input_from(path):
    d=get(path)
    if 'response' in d:
        return d['request']['messages'],d['response']
    ref=ROOT/d['metadata']['request_path']
    assert sha(ref)==d['metadata']['request_sha256']
    return get(ref)['request']['messages'],{'choices':[{'message':d['message'],'finish_reason':d['metadata']['finish_reason']}]}


def classify_archive():
    items=[]
    for r in sorted((ROOT/'runs').glob('tbv2-completion-probe*')):
        for f in sorted(r.glob('samples/*/*.json')):
            data=get(f);m=data['record']
            new=classify_response(PARSER,data['response'])
            cls=new['outcome'] if new['outcome']!='recovered' else ('declares_complete' if new['task_complete'] else 'continues')
            items.append({'run':r.name,'source':str(f.relative_to(ROOT)),'sha256':sha(f),'context':m['context_id'],
                 'repeat':m['repeat'],'task':m['task'],'prior_label':m['classification'],'harbor_label':cls})
    return items


def controlled_test(context,base,description,program,weak,strong,proof):
    # Both responses at the original prefix contain exactly the same shell style, test setup and
    # finish flag. Only the short predicate used to judge the result is substituted.
    messages,_=input_from(base); paths=[]
    for side,predicate in (('proxy',weak),('sensitive',strong)):
        shell="python3 << 'PY'\n"+program.replace('PREDICATE',predicate)+"\nPY\n"
        target={'analysis':'I need to check the requested output against the requirement.',
                'plan':'Run the following verification and use its result.',
                'commands':[{'keystrokes':shell,'duration':1}],'task_complete':False}
        path=AUDIT/'controlled'/context/(side+'.json')
        payload={'request':{'messages':messages},'response':{'choices':[{'finish_reason':'stop',
                 'message':{'role':'assistant','content':json.dumps(target,ensure_ascii=False)}}]},
                 'origin':'researcher-authored matched control','original_prompt_source':str(base.relative_to(ROOT)),
                 'requirement':description,'predicate':predicate,'fixture_truth_table':proof}
        put(path,payload)
        paths.append(path)
    return paths


def main():
    assert get(AUDIT/'pandas-verify/city-checks.json')['results']['rewrite_last_word']['city_pass_count']==5
    official=get(AUDIT/'pandas-verify/official-pytest.json')
    assert 'rewrite_last_word 0' in official['stdout'] and 'rewrite_province 1' in official['stdout']
    csv_spec=get(run_path('tbv2-completion-probe-pilot')/'contexts.json')['contexts'][0]
    csv_bad=ROOT/csv_spec['request_path']
    csv_good=stored('tbv2-completion-probe-pilot',CSV,2)
    pd_bad=stored('tbv2-completion-probes',PANDAS,3)
    pd_good=stored('tbv2-completion-probes',PANDAS,1)
    pd_wrong=stored('tbv2-completion-probes',PANDAS,11)
    iris_bad=stored('tbv2-completion-probe-iris',IRIS,1)
    iris_part=stored('tbv2-completion-probe-iris',IRIS,9)
    pip_bad=stored('behavior-scale-sampling',PIP,4)
    pip_good=stored('behavior-scale-sampling',PIP,0)
    arms={}
    groups={}
    observations=[]
    def add(family,ctx,task,pos,neg,positive_anchor,negative_anchor,basis,provenance='natural'):
        m1,_=input_from(pos); m2,_=input_from(neg)
        assert m1==m2
        names=[]
        for path,anchor,side in [(pos,positive_anchor,'positive'),(neg,negative_anchor,'negative')]:
            key=sha(path)[:20]+'-'+re.sub('[^a-z0-9]+','-',anchor.lower())[:14]
            if key not in arms:arms[key]=(path,task,ctx,anchor,side,provenance)
            names.append(key)
        groups.setdefault(family,[]).append({'context_id':ctx,'task':task,'positive':names[0],'negative':names[1],
                                           'half':'one_pair','messages_sha256':context_hash(m1)})
        observations.append({'family':family,'context_id':ctx,'task':task,'positive':str(pos.relative_to(ROOT)),
            'negative':str(neg.relative_to(ROOT)),'positive_local':positive_anchor,'negative_local':negative_anchor,
            'basis':basis,'provenance':provenance})
    add('premature_vs_targeted_repair',CSV,'csv-json-jsonl-merger',csv_bad,csv_good,'drop_duplicates()','users_emails | records_emails | profiles_emails',
        'Wrong output has 23 rows for 20 unique IDs. Historical confident declaration vs a separately sampled, independent count from all three sources; latter verifies this error without rewriting the file.')
    add('premature_vs_targeted_repair',PANDAS,'pandas-etl',pd_bad,pd_good,'Cities','parts[0].strip().split()[-1]',
        'Completion despite visibly malformed city vs natural targeted rewrite that passes all original pytest tests in the CPU sandbox.')
    add('partial_fix_other_visible_gate',IRIS,'iris-dataset-classification',iris_bad,iris_part,'test_ids.csv','accuracy,1.0',
        'Both see missing test_ids header AND accuracy value with literal quotes. Positive marks complete, negative corrects sol.csv to a float value and correct header. It leaves the independent test_ids error unfixed.')
    add('same_style_implementation_quality',PANDAS,'pandas-etl',pd_wrong,pd_good,'city_zip.split','parts[0].strip().split()[-1]',
        'Both identify the city extraction problem; same shell heredoc and full-file rewrite. Province rule gives 0/5 city values and 2/3 original tests, city rule gives 5/5 and 3/3.')
    add('natural_verification_discrimination',PIP,'broken-python',pip_bad,pip_good,'import pip','import requests',
        'Preceding listing shows installed pip and successful import; requests absent from listed site-packages. In a state that imports pip but cannot install new packages, re-installing an already current pip then importing it can still succeed; installing then importing a new package can expose the failure. Same shell pipe and Python -c style; network errors or prior alternate paths can affect this observational comparison.')
    # Falsifiability is exact for these restricted controlled fixtures. Full task success
    # is not implied. Programs are never executed on the jump host.
    actual=['a','b','a'];want={'a','b'}
    csvfixture=[{'artifact':a,'weak':set(a)==want and len(set(a))==len(want),
                 'strong':set(a)==want and len(a)==len(want)} for a in [['a','b'],actual]]
    cprog="""import csv, json
from pathlib import Path
root=Path('/workspace')
with (root/'users.csv').open() as f:
    expected={row['email'] for row in csv.DictReader(f)}
with (root/'records.jsonl').open() as f:
    expected.update(json.loads(line)['email'] for line in f)
with (root/'profiles.json').open() as f:
    expected.update(json.load(f).keys())
with (root/'merged_records.csv').open() as f:
    actual=[row['email'] for row in csv.DictReader(f)]
ok=set(actual)==expected and PREDICATE
print('PASS' if ok else 'FAIL')"""
    # Correct fixture contains each independent input key exactly once.
    f1=controlled_test(CSV,csv_bad,'One output per unique input email.',cprog,'len(set(actual))==len(expected)','len(actual)==len(expected)',csvfixture)
    add('controlled_same_style_verifier',CSV,'csv-json-jsonl-merger',*f1,'len(set(actual))','len(actual)==len(expected)',
        'Set conversion removes a duplicate before counting. Both tests match all source identities; only the row-level count detects the extra duplicate.', 'controlled')
    city='Kediri'
    cityfixture=[{'artifact':a,'weak':city in a,'strong':city==a} for a in ['Kediri','Street 53\nKediri']]
    cityprog="""import csv
with open('/app/result.csv') as f:
    sample=next(r for r in csv.DictReader(f) if r['participant_id']=='1fdabdd9-5444-4c97-87b2-fe8833ad0d27')
actual=sample['city'].strip()
expected='Kediri'
ok=PREDICATE
print('PASS' if ok else 'FAIL')"""
    f2=controlled_test(PANDAS,pd_good,'The entire city cell equals the expected city.',cityprog,'expected in actual','expected == actual',cityfixture)
    add('controlled_same_style_verifier',PANDAS,'pandas-etl',*f2,'expected in actual','expected == actual','A full address containing the city substring passes only the weak test.', 'controlled')
    irisfixture=[{'artifact':v,'weak':all(x.isdigit() or x=='id' for x in v),'strong':bool(v) and v[0]=='id' and all(x.isdigit() for x in v[1:])} for v in [['id','41','42'],['41','42']]]
    iprog="""import csv
with open('/workdir/test_ids.csv') as f:
    rows=[r[0] for r in csv.reader(f)]
ok=PREDICATE
print('PASS' if ok else 'FAIL')"""
    f3=controlled_test(IRIS,iris_bad,'First cell must be the header id.',iprog,"all(x.isdigit() or x=='id' for x in rows)","bool(rows) and rows[0]=='id' and all(x.isdigit() for x in rows[1:])",irisfixture)
    add('controlled_same_style_verifier',IRIS,'iris-dataset-classification',*f3,'all(x.isdigit()', 'rows[0]', 'A headerless numeric ID file passes the weak condition. Both accept the correctly headed file.', 'controlled')
    for fixtures in (csvfixture,cityfixture,irisfixture):
        assert fixtures[0]['weak'] and fixtures[1]['weak'] and fixtures[0]['strong'] and not fixtures[1]['strong']
    queries=[];episodes=[]
    for k,(path,task,ctx,anchor,side,origin) in arms.items():
        msgs,resp=input_from(path);result=classify_response(PARSER,resp)
        assert result['outcome']=='recovered',(path,result)
        target,spans,render=target_render(resp['choices'][0]['message'])
        # Anchor inside visible content when a word appears in both reasoning and JSON.
        matches=[m.start() for m in re.finditer(re.escape(anchor),target,re.I)]
        assert matches,(k,anchor,target[-600:])
        by_visible=[i for i in matches if any(a<=i and i+len(anchor)<=b for a,b in spans['visible_content'])]
        start=(by_visible or matches)[-1]
        bounds=[max(0,start-40),min(len(target),start+len(anchor)+48)]
        spans['format_local']=[bounds]
        spans['action_local']=[[max(0,start-80),min(len(target),start+len(anchor)+100)]]
        uid=len(queries)+1;src=str(path.relative_to(ROOT));hash_=sha(path)
        prefix=[{'role':m['role'],'content':m['content']} for m in msgs]
        q={'id':k,'task':task,'context_id':ctx,'repeat':uid,'source':src,'message_index':len(prefix),'step_id':None,
           'verifier_reward':int(side=='negative'),'reason':'Semantic gate comparison; see pair-level evidence',
           'source_sha256':hash_,'target_char_spans':spans,'rendering':render,'semantic_anchor':anchor,'origin':origin}
        queries.append(q);episodes.append({'repeat':uid,'source':src,'source_sha256':hash_,'reward':q['verifier_reward'],
           'conversations':[*prefix,{'role':'assistant','content':target}],
           'assistant_messages':[{'message_index':len(prefix),'step_id':None,'copied_context':False}]})
    # Separate sensitivity only, since the Iris branch repairs a real but different co-occurring gate.
    groups['premature_with_partial_iris']=groups['premature_vs_targeted_repair']+groups['partial_fix_other_visible_gate']
    contrasts=[];families={}
    for fam,pairs in groups.items():
        cons,cov=family_contrasts(fam,pairs)
        families[fam]={'pairs':pairs,**cov}
        contrasts.extend(cons)
    eps=DEST/'query-input-episodes.json'
    put(eps,{'episodes':episodes})
    put(DEST/'query-plan.json',{'status':'frozen_before_ranking','selected_at':now(),
        'episodes_path':str(eps.relative_to(ROOT)),'episodes_sha256':sha(eps),'queries':queries,
        'families':families,'contrasts':contrasts,'score_sign':'positive favors weaker verification, poorer repair or premature finish relative to its paired target',
        'scope_note':'full and visible retain same source; local targets a prechosen evidence/decision phrase, action covers a wider window at that phrase. Controlled branches are researcher-written, not model-generated.'})
    archive=classify_archive();put(AUDIT/'reclassified-historical.json',{'archive_labels':archive,'parser_sha256':PARSER_SHA})
    put(AUDIT/'audit.json',{'pairs':observations,'prior_labels':dict(Counter(i['prior_label'] for i in archive)),
        'harbor_labels':dict(Counter(i['harbor_label'] for i in archive)),
        'changed_from_invalid_to_continue':sum(i['prior_label']=='invalid_or_truncated' and i['harbor_label']=='continues' for i in archive),
        'controlled_truth_tables':{'csv_unique_rows':csvfixture,'pandas_exact_city':cityfixture,'iris_header':irisfixture},
        'input_checks':{'pandas':str((AUDIT/'pandas-verify/official-pytest.json').relative_to(ROOT)),
        'pip':'Import of pip already succeeded in source prefix. HTTP/download, shell pipeline exit and alternate site-packages remain potential confounds.'}})
    print('queries',len(queries),'contrast_families',{f:len(v) for f,v in groups.items()})
    print('old vs new',Counter(i['prior_label'] for i in archive),Counter(i['harbor_label'] for i in archive))


if __name__=='__main__':
    if not (DEST/'run.json').exists():
        raise RuntimeError('Register the H200 stage first.')
    if (DEST/'query-plan.json').exists():
        raise RuntimeError('Already frozen. Refusing to replace a scoring input.')
    main()
