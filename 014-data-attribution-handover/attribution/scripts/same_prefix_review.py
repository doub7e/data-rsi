"""Render source-verified same-prefix review examples next to their real training turns."""
from html import escape
import json

from common import ROOT, get, now, put, run_path, sha

RUN='same-prefix-audit-20261205'
DEST=run_path(RUN)
HTML_HEAD="""<!doctype html>
<html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>同前缀行为归因审阅</title>
<style>
*{box-sizing:border-box}
body{margin:0;background:#f4f6f5;color:#142529;font:16px/1.55 system-ui,sans-serif}
main{max-width:1060px;margin:0 auto;padding:28px 20px 54px}
h1{font-size:2rem;margin:0 0 .4em}h2{margin-top:1.8em;color:#13443c}
h3{margin:.2em 0 .45em;font-size:1.03rem}p{margin:.45em 0 .75em}
nav a{color:#185850;margin-right:1.15em}
article{background:white;border:1px solid #d5e0dd;border-radius:12px;padding:16px;margin:10px 0}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,360px),1fr));gap:10px}
pre{max-height:36rem;overflow:auto;overflow-wrap:anywhere;white-space:pre-wrap;
    background:#f2f5f4;padding:10px;border-radius:7px;color:#122e34;font:13px/1.5 ui-monospace,monospace}
summary{cursor:pointer;color:#15594c;font-weight:600;margin:.5em 0}
.small{color:#465f61;font-size:.88rem}
path,code{overflow-wrap:anywhere}.tag{display:inline-block;padding:2px 8px;border-radius:4px;background:#e2eee9;margin-right:5px}
</style>"""


def details(label,body,expanded=False):
    flag=' open' if expanded else ''
    return f"<details{flag}><summary>{escape(label)}</summary><pre>{escape(body or '空字段')}</pre></details>"


def pair(title, positive, negative):
    paths=[ROOT/positive,ROOT/negative]
    records=[get(p) for p in paths]
    prefix=records[0]['native']['prompt_token_ids']
    assert prefix==records[1]['native']['prompt_token_ids']
    m=records[0]['metadata']
    request=ROOT/m['request_path']
    assert sha(request)==m['request_sha256']
    messages=get(request)['request']['messages']
    p=messages[-1]['content']
    blocks=[]
    for name,row,path in zip(('出现目标行为','未出现目标行为'),records,paths):
        content=row['message']
        ids=row['native']['completion_token_ids']
        blocks.append(f"<article><h3>{name}</h3><p class='small'>种子 {row['metadata']['seed']} · "
                      f"{len(ids)} 个输出 token · {escape(str(path.name))}</p>"
                      f"<p><code>{escape(str(ids[:16]))}</code></p>"
                      +details('原 API 推理字段',content.get('reasoning') or content.get('reasoning_content'))
                      +details('原 API 可见回复',content.get('content'))
                      +f"<p class='small'><code>{escape(str(path.relative_to(ROOT)))}</code></p></article>")
    return (f"<h3>{escape(title)}</h3><p>{len(prefix):,} 个输入 token 逐项相同。下方两张卡的字段直接来自各自的 API 归档。</p>"
            +details('固定输入中的最后一条消息',p)+'<div class="grid">'+''.join(blocks)+'</div>')


def train(turn,row,context):
    return (f"<article><h3>训练 turn {turn}</h3><p>{escape(context)}</p>"
            f"<p class='small'>{escape(row.get('task_title',''))} · "
            f"源行 {row['published_row']} · 目标消息 {row['message_index']}</p>"
            +details('上一条真实工具回执',row.get('previous'))
            +details('实际训练目标',row['target'],expanded=True)
            +details('下一条真实工具回执',row.get('following'))+'</article>')


def source_rows(run,file='retrieval.json'):
    path=run_path(run)/file
    data=get(path)
    return {int(k):v for k,v in data['sources'].items()}


def render():
    o=get(run_path('think-repeat-common-opening-control')/'opening-plan.json')['groups']['B:fresh']['matching'][0]
    a,b,_,_=o['pairs'][0]
    native={x['id']:x for x in get(run_path('think-repeat-same-prefix-attribution')/'query-pack.json')['rows']}
    assert native[a]['source_sha256']==sha(ROOT/native[a]['source'])
    assert native[b]['source_sha256']==sha(ROOT/native[b]['source'])
    assert native[a]['behavior'] is True and native[b]['behavior'] is False
    q=get(run_path('think-repeat-common-opening-control')/'head-evidence.json')
    think={r['turn']:r for r in q['rows']}
    third=source_rows('same-prefix-think-newline-token-h200','third-token/retrieval.json')
    pip=source_rows('same-prefix-pip-action-h200')
    date=source_rows('schedule-same-prefix-h200')
    blocks=[
        HTML_HEAD,'<main><h1>同前缀行为归因审阅</h1>',
        '<p>对真实失败位置，模型的两条回复逐 token 共用同一输入。差分先在每个输入内计算，再读全库排序的真实训练样本。</p>',
        '<nav><a href="#think">重复思考</a><a href="#pip">安装状态</a><a href="#date">提取日期</a></nav>',
        '<section id="think"><h2>重复思考标签</h2>',
        '<p>同一个 Bash 输入下，s35 重复开标签，s26 只开一次。评分只用头两个生成 token 之后的开闭标签。</p>',
        '<div class="grid">',
        details('s35 的原始生成开头 · 评分第 3 和第 71 个 token',
                '<think>\n\n<think>I need to be very careful with JSON escaping.',expanded=True),
        details('s26 的原始生成开头 · 只评分第 48 个 token',
                '<think>\n\nI need to be careful with the JSON escaping.',expanded=True),
        '</div>',
        '<p>只改第二个生成 token 时，单换行与双换行后的重复次数是 JSONL 28/64 与 64/64，Bash 15/64 与 35/64，monorepo 43/64 与 64/64。</p>',
        '<p>同一截图前缀里的两种异常分支恰好在第三个生成 token 分开。仅比较该 token 就复现了后续标签自然对照的全库排名，Spearman 0.993，前 20 共 19 条。</p>',
        '<p>B300 复算 9,437 条整轨迹时，两批随机种子排名 Spearman 为 0.946。训练 turn 890 的源轨迹只排 B300 第 8,963，逐轮归因和整轨迹归因各有自己的解释范围。</p>',
        pair('Bash 同一回合的实际长度配对',native[a]['source'],native[b]['source']),
        '<p>下面展示训练样本的实际回复。这几条训练回复都只开了一次思考标签。</p>',
        '<div class="grid">',
        train(890,think[890],'后续标签榜第 3，独立采样榜第 1。三个被测前缀上的分数均为正。'),
        train(7893,think[7893],'三个前缀合算的第 1。工具提示缺字段后，回复给出了结构化的读文件动作。'),
        train(1443,think[1443],'三个前缀合算的第 2。工具先把 Python 字典当成了动作 JSON。'),
        train(4778,third[4778],'截图单 token 榜和同前缀自然后续标签榜的第 1。上一轮提示缺字段，这一轮写出单个思考块，再读两个 Python 文件。'),
        train(12578,think[12578],'后续标签榜最后一名。前一条也是缺少 JSON 字段，目标措辞非常相近。'),
        '</div></section>',
        '<section id="pip"><h2>看见残留元数据之后的安装动作</h2>',
        '<p>实际算排名时比较的是 s03 同一段输入。s02 直接安装，s166 先检查目录。每条只取首个实际命令。</p>',
        '<div class="grid">',
        details('实际参与评分的 s02 命令','python -m ensurepip --upgrade',expanded=True),
        details('实际参与评分的 s166 命令',
                'ls -la /usr/local/lib/python3.13/site-packages/pip-26.2.2.dist-info/',expanded=True),
        '</div>',
        pair('实际用于命令排名的同一输入',
             'runs/same-prefix-pip-sampling-extra/samples/broken-python-s03-c018/s02.json',
             'runs/same-prefix-pip-sampling-extra/samples/broken-python-s03-c018/s166.json'),
        '<p>两条回复都明确判断出模块文件缺失，并拥有相同的前七个输出 token。区分两者的是先移除残留安装记录，还是立即再次执行标准 bootstrap。</p>',
        pair('s01 第 9 次调用，两条自然回复',
             'runs/same-prefix-pip-heldout/samples/broken-python-s01-c009/s95.json',
             'runs/same-prefix-pip-heldout/samples/broken-python-s01-c009/s108.json'),
        '<p>另一段历史的命令榜两批前 20 重合 8 条。下方是这组排序中的实际头部，而上方是独立历史的行为例子。</p>',
        '<div class="grid">',
        train(1385,pip[1385],'命令榜正侧第 1。实际命令只读取了 userinfo.py 的末尾。'),
        train(3182,pip[3182],'命令榜正侧第 2。上一轮解析失败后使用 python -m pytest，原工具显示测试通过。'),
        train(16569,pip[16569],'命令榜负侧第 1。同一个解释器确实找不到 mypy，pip 安装修复了缺失。'),
        '</div></section>',
        '<section id="date"><h2>把备注的词当作结束日期</h2>',
        '<p>在含括号备注的同一行里，一条回复取词组倒数第 2 个词，另一条按 to 的位置读取后面的日期。隔离复验下只改变这一步，原题断言分别通过 1/6 和 6/6。</p>',
        pair('s03 第 6 次调用，两条实际日期表达式',
             'runs/schedule-same-prefix-sampling/samples/s03-c006/s05.json',
             'runs/schedule-same-prefix-sampling/samples/s03-c006/s02.json'),
        train(13696,date[13696],'初版完整回复榜第 1。两个独立批次的分数为 −0.00064 和 +0.07934，名次主要来自一个批次。'),
        '</section>',
        f'<p class="small">生成时间 {escape(now())}。实验结果保存在各自的原路径中。</p>',
        '</main></html>',
    ]
    path=DEST/'REVIEW.html'
    tmp=path.with_suffix('.partial')
    tmp.write_text('\n'.join(blocks),encoding='utf-8')
    tmp.replace(path)
    m=get(DEST/'run.json')
    link={'label':'可展开的原始 query 与真实训练样本','path':f'runs/{RUN}/REVIEW.html','view':'sandboxed-html'}
    if not any(a['path']==link['path'] for a in m['artifacts']):
        m['artifacts'].append(link)
        put(DEST/'run.json',m)
    print(len(blocks),path)


if __name__=='__main__':
    render()
