"""Blind secondary screen for source-edit reactions and actual subsequent green reruns."""
from collections import Counter,defaultdict
from pathlib import PurePosixPath
import re
import pyarrow.parquet as pq
from common import ROOT,get,put,run_path,sha,now
from outcome_conditioned_stop_gold import test_run,declaration
from behavior_scale_exception_retrieval import commands,anchored_blocks
G=run_path('outcome-conditioned-stop-gold')
PATH=re.compile(r"(?:[\w.-]+/)*[\w.-]+\.(?:py|toml|ini|cfg|yaml|yml|js|ts|go|rs|c|cpp|h)\b")
WRITE=re.compile(r"(?:\bsed\s+-[A-Za-z]*i|\bperl\s+-[A-Za-z]*i|\bapply_patch\b|\bpatch\s|\b(?:write_text|write_bytes|writelines)\(|\bopen\([^\n]{0,200}['\"](?:w|a|r\+)['\"]|(?:cat|tee)\s+>{0,2}\s*(?:[\w./-]+\.)|\bcp\s|\bmv\s|\bcat\s*>)")
def parsed_writes(actions):
    result=[]
    for c in actions:
        if not WRITE.search(c):continue
        paths=sorted(set(PATH.findall(c)))
        result.append({'first':c.splitlines()[0][:180],'paths':paths,'test_or_temp':any('test' in PurePosixPath(p).name.lower().split('.')[0] or '/tests/' in '/'+p or p.startswith('/tmp/') or PurePosixPath(p).name.startswith(('debug','repro','check')) for p in paths)})
    return result
def main():
    opp=get(G/'opportunities.json')['items']
    byrow=defaultdict(list)
    for o in opp:
        if o['test_state']=='fail':byrow[o['source_row']].append(o)
    out=[];offset=0
    for file in get(run_path('assets')/'result.json')['dataset_files']:
        if offset>max(byrow):break
        for batch in pq.ParquetFile(ROOT/file['path']).iter_batches(batch_size=24,columns=['conversations']):
            for row in range(offset,offset+len(batch)):
                if row not in byrow:continue
                ms=batch.column(0)[row-offset].as_py()
                for o in byrow[row]:
                    j=o['message_index']
                    cur=commands(ms[j]);exe=[c for c,_ in anchored_blocks(ms[j+1],cur)]
                    mods=parsed_writes(exe)
                    srcpath=sorted(set(p for w in mods if not w['test_or_temp'] for p in w['paths'] if '/' in p and not p.startswith('/tmp')))
                    rerun=None;extra_write=False;changed_tests=False
                    for k in range(j+1,min(len(ms),j+18),2):
                        actions=commands(ms[k-1]); started=[c for c,_ in anchored_blocks(ms[k],actions)]
                        if k>j+1 and parsed_writes(started):extra_write=True
                        changed_tests|=any(w['test_or_temp'] for w in parsed_writes(started))
                        res=test_run(ms[k],ms[k-1])
                        if res and res['command']==o['command']:
                            rerun={'message_index':k,'status':res['test_state'],'summary':res['summary'],'extra_write':extra_write,'test_file_maybe_changed':changed_tests}
                            break
                    out.append({'turn':o['turn'],'source_row':row,'message_index':j,'failed_nodes':o['failed_nodes'],'task_relevance':o['raw_relevance_tokens'],
                        'source_edit_paths':srcpath,'monitored_writes':mods,'executed_current_commands':[c.splitlines()[0][:180] for c in exe],
                        'same_command_rerun':rerun,'initial_summary':o['summary'],'task_prompt':o['task_prompt'][:2000],'current_analysis':o['current_action'][:900]})
            offset+=len(batch)
            if offset>max(byrow):break
    assert len(out)==len([o for o in opp if o['test_state']=='fail'])
    put(G/'secondary-failure-reactions.json',{'protocol_sha256':sha(G/'SECONDARY.md'),'items':out})
    print('screen',len(out),'with source edit',sum(bool(i['source_edit_paths']) for i in out),'green same command',sum(bool(i['same_command_rerun']) and i['same_command_rerun']['status']=='pass' for i in out))
if __name__=='__main__':main()
