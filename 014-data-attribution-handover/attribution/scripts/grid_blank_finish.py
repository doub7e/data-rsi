from collections import Counter
import statistics
from common import finish,get,put,run_path
r='behavior-blank-loop-screen'
d=run_path(r);s=get(d/'source-screen.json');v=get(d/'screen-metrics.json')
c=s['model_cases'];b=s['counts']['b300'];h=s['counts']['h200']
n=[x['max_consecutive_newlines'] for x in c]
assert all(x['finish']=='length' and not x['has_key_anywhere'] for x in c)
lines=['# 模型无限换行是否能在训练监督中找到直接示范','',
'原 12 题 48 条轨迹的 471 次 API 调用中，116 次达到长度上限。在首个带引号的 commands 键之前出现至少 128 个连续真实换行的 26 次调用分属 5 题。26 次均达到 4,096 个总输出 token，整段可见回复都没有该键，Harbor 的固定策略丢弃长度截断的整轮。最长连续换行有 %d–%d 个字符，中位数 %.1f。截断的输出还包括 reasoning，不能把 4,096 个 token 全说成空行。将可见文本重新分词只用于和训练侧比较，无法从 canonical 编码反推实际采样每步发出的 token。'%(min(n),max(n),statistics.median(n)),'',
'训练侧直接读取 rows.arrow 内实际使用的 token ID，逐 turn 只读 turns.jsonl 的 [start, end) 监督区间，不把用户和终端输出当成监督。保留完整训练 target 中首个字面 commands 键之前的文本。B300 全池共有 9,437 条轨迹和 205,393 个监督 turn、79,642,069 个监督 token；H200 已存子集有 19,968 个 turn、7,575,236 个监督 token。','',
'| 数据 | 最长连续换行字符 | 含 ≥128 连续换行的 turn | 含 ≥16 个相同空白 token 的 turn | 含 ≥16 个任意相同 token 的 turn |',
'|---|---:|---:|---:|---:|']
for k,name in [('h200','H200'),('b300','B300 全库')]:
 z=s['counts'][k]
 lines.append(f"|{name}|{s['maxima'][k]['pre_key_newlines']['max']}|{z.get('pre_key_newlines_ge_128',0)}|{z.get('pre_key_same_whitespace_token_ge_16',0)}|{z.get('pre_key_same_token_ge_16',0)}|")
lines+=['','全库可见的字符和 token 极端值属于不同内容。例如最长同一 token 序列是 93 个含下划线的 token，在 turn 1323（源行 66）中出现。它不满足“只输出换行”的机制。按当前定义，两个索引里都没有直接的训练示范。这里不据此判定模型的重复没有间接来源，也不把其他符号的重复检索当作成功归因。没有为此分支申请 GPU。','',
'[全部门槛、原始调用路径与罕见监督样例](source-screen.json)']
(d/'REPORT.md').write_text('\n'.join(lines)+'\n')
finish(r,{'metrics':v|{'all_source_max_pre_command_newlines':s['maxima']['b300']['pre_key_newlines']['max'],'h200_max_pre_command_newlines':s['maxima']['h200']['pre_key_newlines']['max'],'raw_model_calls':len(c)},'report':'REPORT.md'})
