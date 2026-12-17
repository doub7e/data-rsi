"""Write a readable summary from the completed thinking-tag census."""
from collections import Counter
from common import get,put,run_path,sha
from thinking_tag_provenance import D,RUN


def main():
    totals=get(D/'counts.json')
    b=get(D/'benchmark-native.json')
    d=totals['denominators']
    lines=['# 思考标签来自哪一层','',
           '两条截图都显示直接从 vLLM completion ID 解码的文字。它们共享相同的 2,915-token prompt，prompt 以 assistant 消息边界结束。截图中的标签全部在之后生成。73 条归因回复使用的逐 token 目标与这一批归档的生成序列一致。','',
           '| 回复 | 原始标签位置，从0编号 | API 拆分 | Harbor 重放 |','|---|---|---|---|',
           '| s01 | 0 开、2 开、81 闭 | 思考正文在 reasoning，content 从 JSON 开始 | JSON 第 6 行第 101 列转义错误，0 个动作 |',
           '| s03 | 0 开、2 闭、4 开、85 闭 | 第一段只含两个换行，第二段在 content | 同一 JSON 转义错误，另有前后多余文字警告，0 个动作 |','',
           '## 与已发布的训练目标比较','',
           '| 标签形态 | 新 benchmark 336 条 | 其中参与 query 的 73 条 | 已发布训练 205,393 条 | 原 H200 库 19,968 条 | 精确榜前20 | Rank-128 榜前20 |','|---|---:|---:|---:|---:|---:|---:|']
    for key in ('second_open_before_first_close','empty_then_second_open','empty_without_second_open','unclosed_at_end','never_closes','no_think_tags','first_json_like_before_close'):
        title=totals['labels'][key].replace('<think>','`<think>`')
        ns=[b['all'].get(key,0),b['query'].get(key,0),d['stored_tokens'].get(key,0),d['h200'].get(key,0),d['exact_top20'].get(key,0),d['rank128_top20'].get(key,0)]
        lines.append('| '+title+' | '+' | '.join(f'{x:,}' for x in ns)+' |')
    lines+=['',f'公开原文与实际保存的训练目标 token 相互核对，发现思考标签 ID 顺序或开头空白不一致的回合数为 {totals["raw_and_token_checks"]["tag_id_or_whitespace_differences"]}。空块可与“空块后再打开”分别看；后者可以全程标签配对。计数类别允许重叠。','',
       '额外观察为某些训练思考里有一份之前 JSON 的引用，之后还有一个正常的 </think> 和真正的动作 JSON。首轮把“首个看起来像 JSON 的片段”跟实际动作混在了一起。正式计数检查整条目标的开闭标签，不把那些原文算成未闭合；首轮材料留在 attempts/first-pass。','',
       '## 样本及解释','']
    rows=get(D/'training-examples.json')
    for key in ('second_open_before_first_close','empty_then_second_open','unclosed_at_end','no_think_tags','first_json_like_before_close'):
        relevant=[r for r in rows if key in r['indexed_labels']]
        if not relevant:continue
        row=next((r for r in relevant if r['rank_exact'] is not None),relevant[0])
        lines.append(f"- {totals['labels'][key]}的实例是训练 turn {row['turn']}（原始行 {row['published_row']}、消息 {row['message_index']}，精确排名 {row['rank_exact'] or '该来源未进入 H200 索引'}）。下方样本文件保存该回合的原文及前后反馈。")
    lines+=['','查找固定的语法形态只回答公开训练原文中有没有直接先例。该查找既未按题筛选，也没有重排已训练索引。模型为何会生成双块或空块仍需要独立因果证据。','',
           '[逐条 benchmark 生成 token](benchmark-native.json) · [全量分母](counts.json) · [命中位置和既有排名](training-matches.json) · [训练原文](training-examples.json)']
    (D/'REPORT.md').write_text('\n'.join(lines)+'\n')
    result=get(D/'result.json');result['report']='REPORT.md';result['report_sha256']=sha(D/'REPORT.md');put(D/'result.json',result)


if __name__=='__main__':main()

