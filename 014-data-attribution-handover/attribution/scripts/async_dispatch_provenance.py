"""Recover warning sites from real terminal output, plus independent async opportunity and lexical controls."""
from collections import Counter
import json
import re
import sys
from common import ROOT,get,put,run_path,sha,progress

D=run_path('async-dispatch-corpus')
OPP=re.compile(r'\b(?:asyncio|await|async def|AsyncMock|AsyncRetrying)\b')
UNIT=re.compile(r'\bawait\b')
FILE_WARNING=re.compile(r"(?m)^(?P<site>[^\n]{0,300}?:\d+): RuntimeWarning: coroutine ['\x22](?P<callee>[^'\x22\n]+)['\x22] was never awaited")


def register():
    p=D/'warning-adjudication-protocol.json'
    if not p.exists():
        put(p,{'before_inspecting_scores':True,
            'main_control':'Restrict to current commands referencing async markers. Compare actual next warning vs no recorded warning; positive runtime warning is not in itself proof agent introduced it. Source-local AST-known awaited and error are separate outcomes.',
            'readback':'For every reported warning classify whether the stack points to original project, current assistant-authored script, pytest internals, or unknown; require source line in current authored script for concrete provenance. Previous written script execution can be traced by name through original conversation.',
            'lexical_baseline':'Counts of await token in command text and async keyword/stdlib package; normalize per assistant turn for trajectory summaries. Corpus static, no training command executed.'})
        m=get(D/'run.json');m['artifacts'] += [
            {'label':'警告来自哪一行','path':'runs/async-dispatch-corpus/warning-excerpts.json'},
            {'label':'警告审核和关键词对照','path':'runs/async-dispatch-corpus/warning-adjudication-protocol.json'}];put(D/'run.json',m)


def main():
    register()
    if sys.argv[1:]==['register']:return
    import pyarrow.parquet as pq
    from behavior_scale_python_specificity import actions
    src=get(D/'matches.json')
    lookup={(x['source_row'],x['message_index']):x for x in src if x['observed_warning_names']}
    data=[]
    counts=[]
    ids={}
    with (run_path('prepare')/'turns.jsonl').open() as f:
        for line in f:
            x=json.loads(line);ids[x['row'],x['message_index']]=x['index']
    row=0
    for item in get(run_path('assets')/'result.json')['dataset_files']:
        parquet=pq.ParquetFile(ROOT/item['path'])
        for batch in parquet.iter_batches(batch_size=48,columns=['conversations']):
            for scalar in batch.column(0):
                conv=scalar.as_py();history=[]
                for j,m in enumerate(conv):
                    if m['role']!='assistant':continue
                    cmds=actions(m) or [] if OPP.search(m['content']) or (row,j) in lookup else []
                    text='\n'.join(cmds)
                    if (row,j) in lookup:
                        foll=conv[j+1]['content'];hits=[]
                        for match in FILE_WARNING.finditer(foll):
                            callee=match['callee'].split('.')[-1]
                            ctx=foll[match.start():].splitlines()[:3]
                            histories=[]
                            for jj,old in [(j,text),*reversed(history)]:
                                lines=[l.strip()[:220] for l in old.splitlines()
                                       if re.search(r'\b'+re.escape(callee)+r'\s*\(',l) and len(l.strip())<400]
                                if lines: histories.append({'msg':jj,'lines':lines[:3]})
                                if len(histories)>=4:break
                            hits.append({'site':match['site'],'callee':match['callee'],'warning_lines':ctx,'matching_current_or_prior_actions':histories})
                        data.append({'row':row,'turn':lookup[row,j]['turn'],'j':j,'h200':lookup[row,j]['h200'],'hits':hits,
                                     'current_commands':[x.splitlines()[0][:180] for x in cmds if x.strip()]})
                    if OPP.search(text):
                        counts.append({'row':row,'turn':ids.get((row,j)),'j':j,
                            'async_markers':len(OPP.findall(text)),'await_tokens':len(UNIT.findall(text)),
                            'schedule':bool(re.search(r'\b(?:asyncio\.)?(?:create_task|ensure_future|run_until_complete)\s*\(',text)),
                            'nowait':bool(re.search(r'\.put_nowait\s*\(',text))})
                    if cmds:history.append((j,text))
                row+=1
    put(D/'warning-excerpts.json',data)
    put(D/'async-opportunities.json',counts)
    print(row,len(data),len(counts))


if __name__=='__main__':main()

