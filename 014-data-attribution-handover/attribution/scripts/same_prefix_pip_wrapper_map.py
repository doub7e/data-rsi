"""Freeze a disjoint wrapper/payload split of the existing 96 action spans."""

from bisect import bisect_right
from itertools import accumulate
import json
import re
from pathlib import PurePosixPath

from common import ROOT, get, now, put, run_path, sha, state
from pip_action_token_bytes import tokenizer_bytes

RUN = 'same-prefix-pip-wrapper-h200'
D = run_path(RUN)
OLD = run_path('same-prefix-pip-action-h200')
PANEL = run_path('same-prefix-pip-action-panel')
COMMAND = re.compile(
    r'^\s*(?:cd[ \t]+[^;&\n]+(?:&&|;)[ \t]*)?'
    r'(?:(?:sudo|command|exec|env)[ \t]+)?(?P<exe>[\w./+-]+)'
)
PYTHON = re.compile(r'python(?:[0-9]+(?:\.[0-9]+)?)?$')
PY_LAUNCH = re.compile(r'\s+(?:(?:-[uIBsE]+)\s+)*(?:-m|-c)(?=\s|$)')


def half(row, proof, pieces):
    span = row['local_spans']
    assert len(span)==1 and span==proof['local_spans']
    lo,hi=span[0]
    command=proof['keystrokes']
    literal=json.dumps(command,ensure_ascii=False)[1:-1]
    assert literal==proof['original_json_literal'], row['id']
    m=COMMAND.match(command)
    assert m is not None, (row['id'],command)
    cut=m.end()
    if PYTHON.fullmatch(PurePosixPath(m['exe']).name):
        option=PY_LAUNCH.match(command,cut)
        if option:
            cut=option.end()
    widths=[len(pieces[token]) for token in row['completion_token_ids']]
    ends=list(accumulate(widths))
    raw_byte=proof['byte_interval'][0]+len(json.dumps(command[:cut],ensure_ascii=False)[1:-1].encode())
    mid=bisect_right(ends,raw_byte,lo,hi)
    assert lo < mid < hi,(row['id'],command,lo,mid,hi)
    return {'id':row['id'],'wrapper':[[lo,mid]],'payload':[[mid,hi]],'action_tokens':hi-lo,
            'command':command,'wrapper_chars':command[:cut],'wrapper_boundary_byte':raw_byte,
            'boundary_crosses_token':ends[mid-1]!=raw_byte,'source':row['source'],
            'source_sha256':row['source_sha256']}


def register():
    if (D/'run.json').is_file():
        return
    assert (OLD/'complete.json').is_file()
    src = OLD/'query-plan.json'
    old = get(src)
    pieces,tokenizer_sha=tokenizer_bytes()
    action = get(PANEL/'mapping.json')
    assert action['tokenizer_sha256']==tokenizer_sha
    proof={row['id']:row for row in action['decisions']}
    rows=[half(row,proof[row['id']],pieces) for row in old['query_samples']]
    assert len(rows)==96
    put(D/'split-plan.json',{'previous_plan_sha256':sha(src),'tokenizer_sha256':tokenizer_sha,
                            'previous_scores_sha256':sha(OLD/'scores.npz'),'splits':rows})
    put(D/'run.json',{'schema_version':1,'id':RUN,'kind':'analysis','status':'planned','created_at':now(),
        'title':'LoRIF · Python 相同原始回复 · 命令启动与参数分解',
        'parameters':{'source':OLD.name,'scope':'all 19968 H200 turns',
         'rule':'Partition the original first action token span into the first executable and optional '
                'Python -m/-c versus its remaining module, arguments and any later shell segments. '
                'Both use the same number of original action tokens in the denominator. '
                'A split-crossing token is assigned wholly to the payload.'},
        'job':{'provider':'runai','namespace':'runai-cvlab-shuli','name':'lorif-pip-wrapper-1205'},
        'sources':{k:f'runs/{RUN}/{v}.json' for k,v in [
            ('status','state'),('progress','progress'),('results','result')]},
        'artifacts':[{'label':label,'path':f'runs/{RUN}/{file}'} for file,label in [
            ('split-plan.json','每条命令的具体原始 token 划分'),
            ('REPORT.md','命令启动与后续参数的独立批次一致性'),
            ('retrieval.json','全库未经筛选的训练头尾'),
            ('scores.npz','全库实际分数')]]})
    state(RUN,'planned','all_source_action_tokens_partitioned')


if __name__=='__main__':
    register()
