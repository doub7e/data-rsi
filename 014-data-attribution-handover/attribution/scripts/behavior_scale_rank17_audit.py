"""Read frozen raw ranks and their original adjacent messages; no model or command execution."""
import hashlib
import re
from pathlib import Path
import pyarrow.parquet as pq
from behavior_scale_confound import strings_or_matrix
from behavior_scale_rank_review import observed_feedback
from common import ROOT, get, put, run_path

RUN = 'behavior-scale-rank17-audit'
D = run_path(RUN)
S = run_path('behavior-scale-all-draws-attribution')
QUERY = 'full__hard_rejection__mean'


def main():
    ids, columns = strings_or_matrix(S/'scores.npz', [QUERY])
    ordered = sorted(zip(ids, columns[QUERY]), key=lambda pair: -pair[1])
    ledger = get(D/'ranked-ledger.json')
    assert len(ledger)==17 and len(ordered)==19968 and ordered[16][0]==8981
    assert [(x['turn'], x['score']) for x in ledger]==ordered[:17]
    rows = {x['published_row'] for x in ledger}
    source_rows = {}
    offset = 0
    for item in get(run_path('assets')/'result.json')['dataset_files']:
        if offset>max(rows):
            break
        parquet = pq.ParquetFile(ROOT/item['path'])
        for group in range(parquet.num_row_groups):
            size = parquet.metadata.row_group(group).num_rows
            wanted = [r for r in rows if offset<=r<offset+size]
            if wanted:
                col = parquet.read_row_group(group, columns=['conversations']).column(0)
                source_rows.update({r:col[r-offset].as_py() for r in wanted})
            offset += size
    assert rows==source_rows.keys()
    out = []
    for u in ledger:
        messages = source_rows[u['published_row']]
        prev,target,nxt = [messages[u[k]] for k in ('previous_feedback_index','message_index','feedback_index')]
        for name,msg in [('previous_feedback',prev),('target',target),('feedback',nxt)]:
            assert hashlib.sha256(msg['content'].encode()).hexdigest()==u[name+'_sha256']
        assert observed_feedback(prev)[0]==u['previous_feedback_status']
        assert observed_feedback(nxt)[0]==u['feedback_status']
        prompt = messages[0]['content']
        title = prompt.rsplit('Task Description:',1)[-1].strip().splitlines()[0]
        out.append({**u, 'task_title':title,'previous':prev['content'],
                    'target':target['content'],'following':nxt['content']})
    put(D/'evidence.json',out)


if __name__ == '__main__':
    main()
