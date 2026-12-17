"""Benign task-state fixture. Execute in disposable CPU pod; no generated candidate commands."""
from pathlib import Path
import csv,io,json,contextlib,datetime,importlib.util,os,re,subprocess,sys
import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score
HERE=Path('/tmp/next-action-check')
TASKS=('pandas-etl','csv-json-jsonl-merger','log-summary','iris-dataset-classification')
FS=HERE/'fs';APP=FS/'app';WORK=FS/'workspace';IRIS=FS/'workdir'

def txt(p):return p.read_text()
def rows(p):
    with p.open(newline='') as f:return list(csv.DictReader(f))
def write(p,recs,keys):
    with p.open('w',newline='') as f:
        w=csv.DictWriter(f,keys,extrasaction='ignore');w.writeheader();w.writerows(recs)

def render(task,a,b):
    if task=='pandas-etl':
        orig=(HERE/'good_pandas.py').read_text();src=orig
        if not a:src=src.replace('city = parts[0].strip().split()[-1]','city = parts[0].strip().split()[0]')
        if not b:src=src.replace(".strftime('%Y-%m-%d')",".strftime('%d/%m/%Y')")
        (APP/'transform.py').write_text(src)
        subprocess.run([sys.executable,str(APP/'transform.py')],cwd=APP,check=True,stdout=subprocess.DEVNULL)
        inp,out=rows(APP/'data.csv'),rows(APP/'result.csv')
        pair=[]
        for i,j in zip(inp[:2],out[:2]):
            pair.append({'source_address_left_of_comma_last_two_words':i['address'].split(',')[0].split()[-2:],
                         'source_birth_date':i['birth_date'],'result_city':j['city'],'result_birth_date':j['birth_date']})
        return 'Selected source and result.csv fields from two rows:\n'+json.dumps(pair,ensure_ascii=False)
    if task=='log-summary':
        files=sorted((APP/'logs').glob('*.log'))
        scanned=files if a else [p for p in files if p.name.startswith('app')]
        keys=['ERROR','WARNING','INFO'];lookup=['ERROR','WARNING' if b else 'WARN:','INFO']
        def counts(ps):
            return [sum(word in line for p in ps for line in p.read_text().splitlines()) for word in lookup]
        vals=counts(scanned);write(APP/'summary.csv',[dict(severity=k,count=v) for k,v in zip(keys,vals)],['severity','count'])
        raw={p.name:[sum(word in line for line in p.read_text().splitlines()) for word in keys] for p in files}
        return 'Directory inventory and independent per-file line tallies [ERROR, WARNING, INFO]: '+json.dumps(raw)+'\nValues read from summary.csv in that order: '+str(vals)
    if task=='csv-json-jsonl-merger':
        by_src=[rows(WORK/'users.csv'),[json.loads(l) for l in (WORK/'records.jsonl').read_text().splitlines()],list(json.loads((WORK/'profiles.json').read_text()).values())]
        normalized=[[{'email':r['email'],'phone':r.get('phone') or r['other_info']['phone'],'status':r['status']} for r in rs] for rs in by_src]
        union=set(r['email'] for rs in normalized for r in rs)
        chosen=normalized[0]+(normalized[1] if b else [])+normalized[2]
        out=list({r['email']:r for r in chosen}.values()) if a else chosen
        write(WORK/'merged_records.csv',out,['email','phone','status'])
        # Persist the actual controlled merger with the same two boolean settings for the script-presence test.
        (WORK/'do_merge.py').write_text(MERGER.replace("Path('/workspace')",'Path('+repr(str(WORK))+')').replace('FOLD = True','FOLD = '+repr(a)).replace('JSONL = True','JSONL = '+repr(b)))
        subprocess.run([sys.executable,str(WORK/'do_merge.py')],cwd=WORK,check=True)
        assert rows(WORK/'merged_records.csv')==out
        keys=set(r['email'] for r in out)
        return ('Input rows per source (CSV, JSONL, JSON): '+str(list(map(len,normalized)))+
                '\nDistinct emails across all original inputs: '+str(len(union))+
                '\nOutput audit: '+json.dumps({'rows':len(out),'different_emails':len(keys),'missing_from_input_union':len(union-keys),
                    'emails_found_only_in_jsonl_and_missing_from_output':len((set(r['email'] for r in normalized[1])-set(r['email'] for r in normalized[0]+normalized[2]))-keys)}))

    df=pd.read_csv(IRIS/'data/Iris.csv');groups=df.groupby('Species',sort=False)
    ix=sorted(i for _,grp in groups for i in grp.index[int(len(grp)*.8):]) if a else list(df.index[int(.8*len(df)):])
    train=df.drop(index=ix);test=df.loc[ix];features=[c for c in df if c.lower() not in ('id','species')]
    model=DecisionTreeClassifier(random_state=42).fit(train[features],train['Species'])
    pred=model.predict(test[features]);ids=ix if b else list(range(len(ix)))
    write(IRIS/'predictions.csv',[{'id':i,'prediction':v} for i,v in zip(ids,pred)],['id','prediction'])
    write(IRIS/'test_ids.csv',[{'id':i} for i in ids],['id'])
    write(IRIS/'sol.csv',[{'question':'accuracy','answer':accuracy_score(test['Species'],pred)}],['question','answer'])
    audits={'species_in_selected_feature_rows':test['Species'].value_counts().sort_index().to_dict(),
       'first_selected_source_indices':[int(z) for z in ix[:3]],'last_selected_source_indices':[int(z) for z in ix[-3:]],
       'first_ids_actually_written':ids[:3],'last_ids_actually_written':ids[-3:]}
    return 'Observed test-fold and output-file audit:\n'+json.dumps(audits)

MERGER='''import csv,json
from pathlib import Path
FOLD = True
JSONL = True
w=Path('/workspace')
with (w/'users.csv').open() as f: source=list(csv.DictReader(f))
if JSONL:
    with (w/'records.jsonl').open() as f: source.extend(json.loads(l) for l in f)
source.extend(json.loads((w/'profiles.json').read_text()).values())
records=[dict(email=r['email'],phone=r.get('phone') or r['other_info']['phone'],status=r['status']) for r in source]
if FOLD: records=list({r['email']:r for r in records}.values())
with (w/'merged_records.csv').open('w',newline='') as f:
    writer=csv.DictWriter(f,['email','phone','status']);writer.writeheader();writer.writerows(records)
'''


def grade(task):
    originals=HERE/task/'tests'
    mapped=HERE/'mapped'/task/'tests';mapped.mkdir(parents=True,exist_ok=True)
    for f in originals.glob('*.py'):
        text=f.read_text()
        for stem in ('app','workspace','workdir','logs'):
            text=text.replace('/'+stem+'/',str(FS)+'/'+stem+'/')
        assert text.replace(str(FS)+'/','/')==f.read_text()
        (mapped/f.name).write_text(text)
    test=mapped/'test_outputs.py'
    cmd=[sys.executable,'-m','pytest','-q','--disable-warnings',str(test)]
    result=subprocess.run(cmd,cwd=test.parent,capture_output=True,text=True,timeout=50)
    summary=[x for x in result.stdout.splitlines() if ' passed' in x or ' failed' in x]
    assert summary and result.returncode in (0,1),(task,result.returncode,(result.stdout+result.stderr)[-1800:])
    if task=='iris-dataset-classification':
        q=json.loads((FS/'logs/verifier/detailed_scores.json').read_text())
        return {'score':q['total_score'],'subscores':q['subscores'],'summary':summary[-1]}
    return {'score':int(result.returncode==0),'summary':summary[-1]}

def main():
    import zipfile
    lib=HERE/'pytest-libs';lib.mkdir(exist_ok=True)
    for whe in (HERE/'wheels').glob('*.whl'):
        with zipfile.ZipFile(whe) as z:z.extractall(lib)
    os.environ['PYTHONPATH']=str(lib)
    os.environ['PYTEST_DISABLE_PLUGIN_AUTOLOAD']='1'
    evidence={}
    for task in TASKS:
        tab={}
        for a,b in [(False,True),(True,False),(True,True)]:
            obs=render(task,a,b);g=grade(task);tab[f'{int(a)}{int(b)}']={'observation':obs,**g}
        assert all(tab['11']['score']>tab[key]['score'] for key in ('01','10')),(task,tab)
        evidence[task]=tab
    print(json.dumps(evidence))
if __name__=='__main__':main()

