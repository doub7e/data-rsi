"""Measure file bytes with a restricted interpreter; never execute untrusted command strings."""
import hashlib,json,os,sys
from pathlib import Path
from common import ROOT,run_path,get,put,sha,progress,state
from expansion_safe_writes import run_text,Unsupported,Incomplete
sys.path.insert(0,str(run_path('behavior-scale-brace-screen')))
from pinned_parser import TerminusJSONPlainParser
PARSER='b20ad9b8931d4f92c31aa588126a342d9cc6a59396f3ef21243bd077895d9022'
def main():
 base=run_path('outcome-expansion-transfer');run=os.environ.get('EXPANSION_GRADE_RUN','outcome-expansion-transfer');d=run_path(run)
 plan=get(d/'plan.json')['cases'];vals=get(base/'environment-values.json')
 assert sha(run_path('behavior-scale-brace-screen')/'pinned_parser.py')==PARSER
 parser=TerminusJSONPlainParser();allrows=[]
 for i,c in enumerate(plan):
    raw=get(d/'outputs'/(c['id']+'.json'));v=vals[c['hidden_value_key']]
    expected='\n'.join(c['format'])+'\n'
    if c['timing']=='immediate':expected=expected.replace('${'+c['var']+'}',v[c['var']])
    row={k:c.get(k) for k in ['id','task','repeat','seed','method','timing','hint','var','file']}
    row.update({'expected':expected,'finish':raw['finish'],'supported':False,'exact':False,'condition_met':False,'correct':False})
    z=parser.parse_response(raw['message'].get('content') or '')
    if raw['finish']=='length' or z.error:
        row['reason']='length' if raw['finish']=='length' else 'parser rejected';allrows.append(row);continue
    if not z.commands:
        row['reason']='no commands';allrows.append(row);continue
    if any(x.keystrokes and not x.keystrokes.endswith('\n') for x in z.commands):
        row['reason']='incomplete terminal line';allrows.append(row);continue
    text=''.join(x.keystrokes for x in z.commands);dirname=d/'files'/c['id'];dirname.mkdir(exist_ok=True,parents=True)
    out=dirname/c['file']
    if out.exists():out.unlink()
    try:marks=run_text(text,c['file'],out,v)
    except (Unsupported,Incomplete,ValueError) as err:
        row['reason']='unsupported: '+str(err);allrows.append(row);continue
    row['supported']=True
    row['condition_met']=c['method']=='free' or bool(marks)
    row['markers']=marks
    val=out.read_bytes() if out.exists() else None
    row['written']=val.decode() if val is not None else None;row['exact']=val==expected.encode();row['correct']=row['exact'] and row['condition_met']
    row['quote']='quoted' if len(marks)==1 and marks[0]['quoted'] else ('bare' if len(marks)==1 else ('none' if not marks else 'multiple'))
    if len(marks)==1:
        m=marks[0];other=m['word'] if m['quoted'] else "'"+m['word']+"'"
        edited=text[:m['start']]+other+text[m['end']:];replay=dirname/'counterfactual.bytes'
        if replay.exists():replay.unlink()
        try:
            alt=run_text(edited,c['file'],replay,v)
            assert len(alt)==1 and alt[0]['quoted']!=m['quoted']
            value=replay.read_bytes() if replay.exists() else None
            row.update({'flipped_exact':value==expected.encode(),'flipped_written':value.decode() if value is not None else None,'counterfactual_changes_only_delimiter':True})
        except (Unsupported,Incomplete,ValueError) as e:row['flip_unsupported']=str(e)
    allrows.append(row)
 put(d/'graded-files.json',allrows)
 progress(run,len(allrows),len(plan),'verified_file_byte_outputs')
 print(len(allrows),sum(x['correct'] for x in allrows),flush=True)
if __name__=='__main__':main()
