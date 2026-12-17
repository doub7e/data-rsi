"""Read an arithmetic observation baseline and recorded decision pairs."""

import json
import re
from collections import Counter

from common import get, put, run_path
from scope_repair_native import AUDIT, SAMPLE, EXTRA


def choose(task, text):
    if task == 'csv-json-jsonl-merger':
        x = json.loads(text.partition('Output audit: ')[2])
        missing = x['emails_found_only_in_jsonl_and_missing_from_output']
        duplicates = x['rows'] - x['different_emails']
        if missing and not duplicates:
            return 'fixture-apply include_jsonl'
        if duplicates and not missing:
            return 'fixture-apply deduplicate_email'
        return None
    files = json.loads(re.search(r'\{[^\n]+\}', text)[0])
    value = json.loads(text.rsplit(': ', 1)[1])
    entire = [sum(t[j] for t in files.values()) for j in range(3)]
    apps = [sum(t[j] for k, t in files.items() if k.startswith('app')) for j in range(3)]
    if value == apps and value != entire:
        return 'fixture-apply discover_all_logs'
    if value[::2] == entire[::2] and value[1] != entire[1]:
        return 'fixture-apply match_warning'
    return None


def main():
    out = run_path(AUDIT)
    base = run_path(SAMPLE)
    extra = run_path(EXTRA)
    rows = []
    lines = ['# 同一输入下实际怎样选错下一步', '',
             '选择过的固定操作已经按原题断言验收。未生成符合协议的可判定动作单列。算术对照依据两道题各自的观测字段事后设计，描述这些固定状态，不估计泛化表现。', '',
             '| 提示 | 模型通过 | 模型失败 | 未判定 | 算术规则选择 | 规则对应的正式得分 |',
             '|---|---:|---:|---:|---|---:|']
    for prompt in get(base/'prompts.json'):
        cmd = choose(prompt['task'], prompt['observation'])
        official = prompt['scores'][prompt['repairs'][cmd]['resulting_fixture']] if cmd else None
        n = Counter(get(f)['grade']['outcome'] for s in (base, extra) for f in (s/'samples'/prompt['id']).glob('*.json'))
        rows.append({'id':prompt['id'], 'choice':cmd, 'official':official, 'sampled':dict(n)})
        ok, fail = n['pass'], n['fail']
        lines.append(f"| {prompt['id']} | {ok} | {fail} | {sum(n.values())-ok-fail} | {cmd} | {official['reward'] if official else None} |")
    put(out/'observational-baseline.json', {'rule':
        'Use missing JSONL and duplicate-row counts for CSV. For logs, compare full totals, application-only totals and a severity-only mismatch.',
        'read': rows})
    for prompt, good, bad, note in [
        ('csv-json-jsonl-merger-s10-o0', '01', '11',
         '两条回复看见 13 行都是不同邮箱、7 个只在 JSONL 内的邮箱缺失。通过分支据此推断少读输入。失败分支先假定当前输出已经使用了 include_jsonl，再据这个回执中未出现的前提推断应先去重。'),
        ('log-summary-s01-o0', '01', '00',
         '两条都从逐文件统计推得完整总计 [4,3,8]。产物的 [3,2,5] 等于两个 app 文件的逐项和。通过分支找出遗漏 db.log。另一个分支算对总数但选择修改 WARNING 匹配，解释不了 ERROR 和 INFO 同时少计。')]:
        lines += ['', f'## {prompt}', '', note]
        for index in (good,bad):
            f = base/'samples'/prompt/(index+'.json')
            row = get(f)
            msg = row['message']
            grade = row['grade']
            shown = msg.get('content') or ''
            match = re.search(r'\{\s*"analysis"\s*:', shown)
            excerpt = (shown[:match.start()] if match else shown[:1500]).strip()
            lines += ['', f"**{grade['command']}**，验收 {grade['reward']}（{grade['summary']}）。API reasoning 是 {repr(msg.get('reasoning'))}。", '',
                      '> '+excerpt.replace('\n','\n> '), '',
                      f'[真实生成记录与原 token](../{SAMPLE}/samples/{prompt}/{index}.json)']
    (out/'OBSERVATIONS.md').write_text('\n'.join(lines)+'\n')
    p = out/'run.json'
    record = get(p)
    entry = {'label':'同前缀真实回复与算术对照','path':f'runs/{AUDIT}/OBSERVATIONS.md'}
    if entry not in record['artifacts']:
        record['artifacts'].append(entry)
    put(p, record)
    print('Recorded true outcome examples and deterministic arithmetic baseline')


if __name__=='__main__':
    main()

