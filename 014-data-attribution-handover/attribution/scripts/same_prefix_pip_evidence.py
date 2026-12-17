"""Verify and summarize observed alternatives for the paired pip prompt."""
from collections import Counter
import re

from common import ROOT, get, put, run_path, sha

SAMPLE = run_path('same-prefix-pip-sampling')
PANEL = run_path('same-prefix-pip-alternative-panel')
FOCUS = 'broken-python-s03-c018'


def main():
    strict = {r['id']:r for r in get(SAMPLE/'classification.json')['classifications']}
    pack = get(PANEL/'query-pack.json')
    references = {}
    groups = Counter()
    for row in pack['samples']:
        if row['prefix_id'] != FOCUS:
            continue
        assert row['source_sha256'] == strict[row['id']]['source_sha256']
        axis = row['observed_action']
        if row['behavior'] is False and 'other_interpreter' in axis:
            axis = 'other_interpreter'
        groups[(row['cohort'],axis)] += 1
        if row['behavior'] is not None:
            references.setdefault((row['cohort'],axis),row)
    out = ['# 同一 Python 失败回合的实际动作对照','',
        's03 的两批每批 32 条原始回复，固定历史 20,626 token。宽口径对照的正向含义是继续原样 bootstrap。'
        '负向包含明确采取其他动作的回复。其中系统包重装也可能失败，保留每个动作的实际回复。','',
        '| seed 批 | 原样重试 | 先处理旧元数据 | 改用系统包或另一解释器 | 其他和未判定 |',
        '| --- | ---: | ---: | ---: | ---: |']
    for batch in ('a','b'):
        a=groups[batch,'bootstrap_with_metadata_left']
        b=groups[batch,'remove_stale_metadata_first']
        c=groups[batch,'other_interpreter']
        out.append(f'| {batch} | {a} | {b} | {c} | {32-a-b-c} |')
    out += ['','每个已知类别显示原始 seed 顺序中第一条可用回复，并核对原始采样文件的哈希。']
    evidence = []
    for (batch,action),row in sorted(references.items()):
        path = ROOT / row['source']
        assert sha(path) == row['source_sha256']
        raw = get(path)
        msg = raw['message']
        body = msg.get('content') or ''
        split = re.search(r'"analysis"\s*:\s*"([^"]+)', body)
        analysis = split.group(1) if split else body[:220]
        cmds = strict[row['id']]['commands']
        evidence.append({'id':row['id'],'cohort':batch,'category':action,'analysis':analysis,
                         'commands':cmds,'source':row['source'],'source_sha256':row['source_sha256']})
        out.extend(['',f"### {row['id']} · {action}",'',f'> {analysis.strip()}', '',
                    '\n'.join('    '+x.strip() for x in cmds),
                    '', f"[原始回复](../{path.relative_to(PANEL.parent).as_posix()})"])
    out.extend(['','[原题两种关键操作的验收](../outcome-pip-state-verifier/REPORT.md)'])
    (PANEL/'REVIEW.md').write_text('\n'.join(out)+'\n')
    put(PANEL/'examples.json',evidence)
    m = get(PANEL/'run.json')
    for file,label in [('REVIEW.md','实际原始话术与命令'),('examples.json','示例来源和真实内容')]:
        rel=f'runs/{PANEL.name}/{file}'
        if not any(x['path']==rel for x in m['artifacts']):
            m['artifacts'].append({'label':label,'path':rel})
    put(PANEL/'run.json',m)


if __name__=='__main__':
    main()
