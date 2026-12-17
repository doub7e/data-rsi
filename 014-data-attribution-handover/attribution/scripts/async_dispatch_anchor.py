"""Read one original training example and its neighboring observations; no execution."""
from common import ROOT,run_path,get,put,now
D=run_path('async-dispatch-failing-function')
def main():
    import pyarrow.parquet as pq, hashlib,json
    wanted=767;j=9;offset=0
    for item in get(run_path('assets')/'result.json')['dataset_files']:
        f=pq.ParquetFile(ROOT/item['path'])
        for g in range(f.num_row_groups):
            size=f.metadata.row_group(g).num_rows
            if offset<=wanted<offset+size:
                msgs=f.read_row_group(g,columns=['conversations']).column(0)[wanted-offset].as_py()
                ref=next(x for x in get(run_path('async-dispatch-corpus')/'matches.json') if x['turn']==16162)
                assert hashlib.sha256(msgs[j]['content'].encode()).hexdigest()==ref['target_sha256']
                assert hashlib.sha256(msgs[j+1]['content'].encode()).hexdigest()==ref['observation_sha256']
                put(D/'original-evidence.json',{'row':wanted,'turn':16162,'j':j,'task':msgs[0]['content'].rsplit('Task Description:',1)[-1],
                   'adjacent':msgs[j-1:j+3],'later_messages':msgs[j+3:],'source_sha256':ref['target_sha256'],'feedback_sha256':ref['observation_sha256']})
                return
            offset+=size
if __name__=='__main__':main()

