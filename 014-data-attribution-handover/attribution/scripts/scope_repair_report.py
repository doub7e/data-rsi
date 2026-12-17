"""Publish exact raw heads for a state-conditional input-coverage query."""

from collections import defaultdict
from html import escape
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

from common import ROOT, finish, get, progress, put, run_path, sha, state
from scope_repair_native import AUDIT, SAMPLE, SOURCE, SOURCE_REPORT
from behavior_native_export_evidence import training_records


def f(x):
    return f'{x:+.6f}'


def details(label, text):
    return f'<details><summary>{escape(label)}</summary><pre>{escape(text)}</pre></details>'


def adjusted(expected, replies, vector):
    values = defaultdict(lambda: [0.,0.])
    for q,score in zip(replies, vector):
        w = q['signed_weight']
        values[q['task'],q['state']][int(w < 0)] += abs(w) * score
    if abs(sum(a-b for a,b in values.values())-expected)>2e-5:
        raise ValueError('Per-task weighted replies do not reconstruct the total score')
    return [{'task': task, 'state': name, 'positive': a, 'negative': b}
            for (task,name),(a,b) in sorted(values.items())]


def write_html(path, metrics, samples, prompts, source_rows):
    safe_title = '输入覆盖故障 · 实际召回样本'
    chunks=[f'''<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{safe_title}</title>
<style>
:root {{ color-scheme: light dark; font-family: system-ui,sans-serif; }}
body {{ margin: 3vw auto; padding: 0 3vw; max-width: 75rem; line-height: 1.6; }}
pre {{ white-space: pre-wrap; overflow-wrap: anywhere; max-height:30rem; overflow:auto; padding:1rem; border:1px solid #85858566; }}
article {{ border-block-end:1px solid #85858566; padding-block:1.5rem; }}
a {{ color: #4e8cf9; }}
details {{ margin-block: .75rem; padding: .25rem .5rem; }}
dt,summary {{ font-weight:600; cursor:pointer; }}
td,th {{ padding:.35rem .55rem; text-align:left; border-block-end:1px solid #85858566; }}
table {{ border-collapse:collapse; display:block; max-width:100%; overflow:auto; }}
</style></head><body><h1>{safe_title}</h1><p>未筛选的原始 H200 turn 排名，共 {metrics['training_turns']:,} 条。这里的训练工具回执来自原轨迹。Benchmark 回复只选择已经通过原 verifier 测量的动作，转移使用保存的官方 verifier 分数。</p>''']
    chunks.append('<nav><a href="#query">状态与模型回复</a> · <a href="#training">训练回合</a></nav>')
    chunks.append('<h2 id="query">状态与模型回复</h2>')
    for p in prompts.values():
        rec=source_rows[p['id']]
        task=f'{p["task"]} · 状态 {p["state"]} · 操作顺序 {p["order"]+1}'
        chunks.append(f'<article><h3>{escape(task)}</h3>')
        chunks.append(f'<pre>{escape(p["observation"])}</pre>')
        rows=[f'{key}: {v["summary"]} · 奖励 {v["reward"]}' for key,v in p['scores'].items()]
        chunks.append(details('正式验收和实际提示', '\n'.join(rows)+'\n\n'+p['messages'][0]['content']))
        for r in rec:
            m = r['message']
            label=f'{r["id"]} · {r["grade"]["outcome"]}'
            if r['grade'].get('command'):
                label+=' · '+r['grade']['command']
            chunks.append(details(label, json.dumps(r['grade'], ensure_ascii=False, indent=2)
                +'\n\n思考通道\n'+str(m.get('reasoning') or m.get('reasoning_content') or '')
                +'\n\n可见通道\n'+str(m.get('content') or '')))
        chunks.append('</article>')
    chunks.append('<h2 id="training">训练回合</h2>')
    for row in samples:
        p=row['parts']; title=f'#{row["full_rank"]} · turn {row["turn"]} · {row["task_title"]}'
        chunks.append(f'<article id="turn-{row["turn"]}"><h3>{escape(title)}</h3>')
        chunks.append('<p>仅思考排名 '+str(row['thought_rank'])+' · 完整分数 '+f(p['full']['score'])+'</p>')
        chunks.append('<table><thead><tr><th>训练相关度分量</th><th>匹配状态的动作</th><th>不匹配动作</th><th>差</th></tr></thead><tbody>')
        for part,name in [('full','完整回复'),('first_two','前两个 token'),('thought','思考正文'),('remainder','其他内容')]:
            r=p[part];chunks.append(f'<tr><td>{name}</td><td>{f(r["pass"])}</td><td>{f(r["fail"])}</td><td>{f(r["score"])}</td></tr>')
        chunks.append('</tbody></table>')
        for key,n in [('previous','前一条真实观察'),('target','召回的助手回复'),('following','下一条真实工具回执')]:
            chunks.append(details(n,row.get(key) or '没有可核实记录'))
        hist='\n\n'.join(m['role']+'\n'+(m['content'] or '') for m in row['conversations'])
        chunks.append(details('训练轨迹 · 截至下一真实回执',hist))
        vals='\n'.join(f'{r["task"]} · {r["state"]}    匹配 {f(r["positive"])}    不匹配 {f(r["negative"])}' for r in row['state_scores'])
        chunks.append(details('按任务状态分解的加权分数', vals))
        chunks.append('<p>'+escape(row['source']['path'])+' · 语料行 '+str(row['published_row'])+' · 消息位置 '+str(row['message_index'])+'</p></article>')
    chunks.append('</body></html>')
    path.write_text('\n'.join(chunks)+'\n')


def main():
    stage = run_path(AUDIT)
    state(AUDIT,'running','extracting_ranked_training_evidence')
    sample = run_path(SAMPLE)
    plan = get(stage/'query-plan.json')
    sc = get(stage/'audit-scores.json')
    queries = [q for q in plan['queries'] if q['id'] in set(sc['query_ids'])]
    sample_summary = get(sample/'result.json')['metrics']
    top = [int(i) for i in dict.fromkeys(sc['heads']['full'][:10]+sc['heads']['thought'][:10]+sc['heads']['remainder'][:5])]
    dataset = dict(training_records(set(top)))
    cases = []
    for t in top:
        row = {**dataset[t], **sc['cases'][str(t)]}
        row['state_scores'] = adjusted(row['parts']['full']['score'], queries, row['reply_scores']['full'])
        cases.append(row)

    prompts = {r['id']: r for r in get(sample/'prompts.json')}
    replies = defaultdict(list)
    for path in sorted((sample/'samples').glob('*/*.json')):
        data = get(path)
        replies[data['prompt_id']].append({k: v for k,v in data.items() if k != 'native'})
    a = [q for q in queries if q['label']=='pass']
    b = [q for q in queries if q['label']=='fail']
    from scope_repair_native import EXTRA
    extra = run_path(EXTRA)
    if (extra/'complete.json').exists():
        for path in sorted((extra/'samples').glob('*/*.json')):
            row = get(path)
            replies[row['prompt_id']].append({k:v for k,v in row.items() if k != 'native'})
    summary = {'training_turns':19968, 'sampled_replies':sum(len(v) for v in replies.values()),
               'matched_prompts':len({q['prompt_id'] for q in queries}), 'pass_replies':len(a), 'fail_replies':len(b),
               'reviewed_training_turns':len(top)}
    put(stage/'audit-evidence.json',{'summary':summary,'queries':queries,'prompts':prompts,'sample_payload':dict(replies),
                                   'training':cases,'fixture_sha256':sha(SOURCE)})
    with NamedTemporaryFile(mode='w', encoding='utf-8', dir=stage, delete=False) as output:
        partial=Path(output.name)
        for row in cases:
            output.write(json.dumps(row,ensure_ascii=False)+'\n')
    partial.replace(stage/'review-training.jsonl')
    write_html(stage/'REVIEW.html', summary, cases, source_rows=replies, prompts=prompts)

    lines = [
        '# 根据真实输入覆盖故障选择修复 · 全库归因', '',
        '两个原任务各用两种实测状态。同一题中，两种修复在两个状态交换胜负。输入有真实文件和产物观测，正式验收来自已记录的隔离测试。模型只提出命令，若它与已经验证的两种操作逐字匹配，才评其对应状态下的真实验收分数。', '',
        '| 题 | 状态 | 选项顺序 | 通过 | 失败 | 其他 |', '|---|---|---:|---:|---:|---:|',
    ]
    all_state_results = get(sample/'results-by-state.json')
    if (extra/'complete.json').exists():
        all_state_results += [{**r,'task':r['task']+' 补采'} for r in get(extra/'results-by-state.json')]
    for p in all_state_results:
        o=p['outcomes'];other=sum(v for k,v in o.items() if k not in ('pass','fail'))
        lines.append(f"| {p['task']} | {p['state']} | {p['order']+1} | {o.get('pass',0)} | {o.get('fail',0)} | {other} |")
    lines += ['', f"同一输入同时观测到通过和失败，并有可定位的原始思考边界后，共得到 {len(a)} 条通过、{len(b)} 条失败，来自 {summary['matched_prompts']} 个提示。",
              '两种结果分别在同提示内平均，均匀平均主对照纳入的显示顺序和两状态。三个分量采用完整回复的共同分母。精确曲率在 19,968 条既有投影训练梯度上按历史逐层阻尼重算。', '',
              '| 原始完整排名 | 仅思考排名 | 训练 turn | 题名 | 完整分数 | 前两 token | 思考正文 | 其他内容 |',
              '|---:|---:|---:|---|---:|---:|---:|---:|']
    for row in cases:
        parts=row['parts'];title=row['task_title'].replace('|',r'\|')
        lines.append(f"| {row['full_rank']} | {row['thought_rank']} | {row['turn']} | {title} | "+' | '.join(f(parts[k]['score']) for k in ('full','first_two','thought','remainder'))+' |')
    lines += ['', '页中逐条给出分数对两个任务状态的含义，可对照召回的训练动作及其真实前后观察。训练样本没有根据关键词、题材或人的预设过滤。', '',
              '[真实轨迹审阅页](REVIEW.html) · [原始数据](audit-evidence.json) · [已实测的验收交叉](../next-action-outcome-crossover/REPORT.md)']
    if plan['single_state_tasks']:
        lines += ['', '跨状态主对照仅取在两个状态都观察到成功和失败的任务：'+', '.join(plan['main_tasks'])+'。辅助单状态任务 '+', '.join(plan['single_state_tasks'])+' 的排名已单列。', '[单状态全库评分](scores-single-state.npz) · [辅助召回编号和分数](audit-scores-single-state.json)']
    (stage/'REPORT.md').write_text('\n'.join(lines)+'\n')
    reg=get(stage/'run.json')
    reg['sources']['training_data']=f'runs/{AUDIT}/review-training.jsonl'
    for link in reg['artifacts']:
        if link['path'].endswith('REVIEW.html'):
            link['view']='sandboxed-html'
            link['label']='真实训练样本与模型行为审阅页'
    put(stage/'run.json',reg)
    progress(AUDIT,3,3,'ordered_panel_and_evidence_complete')
    finish(AUDIT,{'metrics':summary,'scores':'scores.npz','evidence':'audit-evidence.json',
                  'fixture_sha256':sha(SOURCE),'maximum_sampled_gram_residual':sc['maximum_sampled_gram_residual']})
    print('SCOPE_RETRIEVAL_COMPLETE',summary,flush=True)


if __name__ == '__main__':
    main()

