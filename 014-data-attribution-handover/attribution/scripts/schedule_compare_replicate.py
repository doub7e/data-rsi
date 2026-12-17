"""Compare independently seeded s03 rankings in the same fixed training pool."""
import math
from pathlib import Path
import struct
import zipfile

from common import get, put, run_path
from top_readback_context import matrix_entry

BASE = run_path('schedule-same-prefix-h200')
NEW = run_path('schedule-same-prefix-replicate-h200')


def strings(z,key):
    h,b=matrix_entry(z,key)
    n=int(h['descr'][2:])*4
    return [b[i:i+n].decode('utf-32-le').rstrip('\0') for i in range(0,len(b),n)]


def read(d, column):
    with zipfile.ZipFile(d/'scores.npz') as z:
        scopes = strings(z,'scope')
        columns = strings(z,'query')
        _, raw_ids = matrix_entry(z,'source_id')
        ids = [i for (i,) in struct.iter_unpack('<q',raw_ids)]
        assert len(ids)==len(set(ids))==19968
        head,binary=matrix_entry(z,'exact')
        shape=head['shape']
        assert shape==(len(scopes),len(columns),len(ids)) and head['descr']=='<f8'
        a=memoryview(binary).cast('d')
        values={}
        for j,scope in enumerate(scopes):
            offset=(j*len(columns)+columns.index(column))*len(ids)
            values[scope]=a[offset:offset+len(ids)]
    return ids,values


def summarize(a,b):
    na=sorted(range(len(a)),key=a.__getitem__)
    nb=sorted(range(len(b)),key=b.__getitem__)
    if min(a)==max(a) or min(b)==max(b):
        return None
    mid=(len(a)-1)/2
    r=[0]*len(a)
    for j,i in enumerate(na):
        r[i]=j
    r2=sum((j-mid)*(j-mid) for j in range(len(a)))
    spearman=sum((r[i]-mid)*(j-mid) for j,i in enumerate(nb))/r2
    return {'spearman':spearman,'shared_top20':len(set(na[-20:])&set(nb[-20:])),
            'shared_bottom20':len(set(na[:20])&set(nb[:20]))}


def main():
    assert (NEW/'complete.json').is_file()
    assert get(BASE/'query-plan.json')['paired_prefixes'][0]=='s03-c006'
    assert get(NEW/'query-plan.json')['paired_prefixes']==['s03-c006']
    a,orig=read(BASE,'prefix_0')
    b,fresh=read(NEW,'mean')
    assert a==b
    result={key:summarize(orig[key],fresh[key]) for key in orig.keys()}
    put(NEW/'against-original-s03.json',result)
    lines=['','## 同一 s03 原批次与独立新批次','',
           '这里把原批次单独的 s03 分数与新 s03 分数对照。前缀和训练库相同，随机种子严格不重合。原批次用 18 条已判定回复，新批次用 59 条。','',
           '| 损失范围 | 全库 Spearman | 前 20 重合 | 后 20 重合 |',
           '| --- | ---: | ---: | ---: |']
    for k,v in result.items():
        if v is not None:
            lines.append(f"| {k} | {v['spearman']:+.4f} | {v['shared_top20']} | {v['shared_bottom20']} |")
    p=NEW/'REPORT.md'
    marker='\n## 同一 s03 原批次与独立新批次'
    base=p.read_text().split(marker,1)[0].rstrip()
    p.write_text(base+'\n'+'\n'.join(lines)+'\n')
    meta=get(NEW/'run.json')
    artifact={'label':'与原批次 s03 的全库独立对照','path':f'runs/{NEW.name}/against-original-s03.json'}
    if artifact not in meta['artifacts']:
        meta['artifacts'].append(artifact)
        put(NEW/'run.json',meta)
    print(result)


if __name__=='__main__':
    main()
