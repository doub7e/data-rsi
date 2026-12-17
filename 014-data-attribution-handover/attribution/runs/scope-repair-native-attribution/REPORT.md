# 根据真实输入覆盖故障选择修复 · 全库归因

两个原任务各用两种实测状态。同一题中，两种修复在两个状态交换胜负。输入有真实文件和产物观测，正式验收来自已记录的隔离测试。模型只提出命令，若它与已经验证的两种操作逐字匹配，才评其对应状态下的真实验收分数。

| 题 | 状态 | 选项顺序 | 通过 | 失败 | 其他 |
|---|---|---:|---:|---:|---:|
| csv-json-jsonl-merger | 01 | 1 | 1 | 1 | 14 |
| csv-json-jsonl-merger | 01 | 2 | 2 | 1 | 13 |
| csv-json-jsonl-merger | 10 | 1 | 11 | 1 | 4 |
| csv-json-jsonl-merger | 10 | 2 | 6 | 1 | 9 |
| log-summary | 01 | 1 | 5 | 5 | 6 |
| log-summary | 01 | 2 | 4 | 4 | 8 |
| log-summary | 10 | 1 | 10 | 0 | 6 |
| log-summary | 10 | 2 | 6 | 0 | 10 |
| log-summary 补采 | 10 | 1 | 19 | 0 | 21 |
| log-summary 补采 | 10 | 2 | 25 | 0 | 15 |

同一输入同时观测到通过和失败，并有可定位的原始思考边界后，共得到 20 条通过、4 条失败，来自 4 个提示。
两种结果分别在同提示内平均，均匀平均主对照纳入的显示顺序和两状态。三个分量采用完整回复的共同分母。精确曲率在 19,968 条既有投影训练梯度上按历史逐层阻尼重算。

| 原始完整排名 | 仅思考排名 | 训练 turn | 题名 | 完整分数 | 前两 token | 思考正文 | 其他内容 |
|---:|---:|---:|---|---:|---:|---:|---:|
| 1 | 2 | 10314 | OAuth1 signature verification broken for HMAC-SHA512 and PLAINTEXT methods | +0.233505 | -0.000003 | +0.383116 | -0.149607 |
| 2 | 3 | 18336 | DevOutput context manager missing __enter__ method | +0.190368 | -0.000008 | +0.288998 | -0.098622 |
| 3 | 5 | 17724 | Config.all_members() returns incorrect member data structure | +0.154528 | -0.000007 | +0.243255 | -0.088720 |
| 4 | 6 | 7233 | Client authentication logic inverted in OAuth2 endpoints | +0.151349 | -0.000001 | +0.227995 | -0.076645 |
| 5 | 13 | 18430 | RepoManager missing __init__ method causes AttributeError | +0.148572 | -0.000000 | +0.180535 | -0.031963 |
| 6 | 8 | 10175 | MAC token header generation broken after recent changes | +0.140365 | +0.000001 | +0.206780 | -0.066416 |
| 7 | 16 | 3054 | RequestValidator methods no longer raise NotImplementedError | +0.138804 | +0.000003 | +0.174651 | -0.035849 |
| 8 | 4 | 13668 | Comment line detection broken for lines starting with comment characters | +0.138654 | -0.000004 | +0.252332 | -0.113674 |
| 9 | 23 | 19136 | # Bug: Permissions schema update not working correctly | +0.135780 | +0.000010 | +0.144040 | -0.008270 |
| 10 | 12 | 558 | RequestValidator methods silently fail instead of raising NotImplementedError | +0.129650 | -0.000003 | +0.182241 | -0.052588 |
| 19964 | 1 | 7617 | RSA-SHA512 signature function uses wrong hash algorithm | -0.142477 | -0.000020 | +0.759453 | -0.901910 |
| 14 | 7 | 16772 | # RPC methods not working correctly | +0.125160 | +0.000001 | +0.208522 | -0.083364 |
| 152 | 9 | 16071 | # Bug in retry_if_not_exception_message class | +0.065841 | -0.000003 | +0.199084 | -0.133239 |
| 93 | 10 | 16599 | # Missing import for iscoroutinefunction in tenacity | +0.073111 | -0.000009 | +0.194466 | -0.121346 |
| 24 | 2787 | 161 | RequestValidator methods should raise NotImplementedError but return values instead | +0.096544 | +0.000001 | +0.022267 | +0.074276 |
| 108 | 7833 | 2437 | Request token endpoint returns wrong status codes and response format | +0.070374 | +0.000001 | +0.005481 | +0.064893 |
| 10779 | 19891 | 2148 | Metadata endpoint returns empty claims and incorrect HTTP status code | -0.001543 | +0.000000 | -0.065137 | +0.063594 |
| 394 | 13434 | 15840 | AsyncRetrying object causes infinite recursion when used as iterator | +0.052227 | -0.000001 | -0.007911 | +0.060139 |
| 16 | 174 | 10345 | OAuth1 signature verification broken for HMAC-SHA512 and PLAINTEXT methods | +0.119172 | +0.000000 | +0.059215 | +0.059956 |

页中逐条给出分数对两个任务状态的含义，可对照召回的训练动作及其真实前后观察。训练样本没有根据关键词、题材或人的预设过滤。

[真实轨迹审阅页](REVIEW.html) · [原始数据](audit-evidence.json) · [已实测的验收交叉](../next-action-outcome-crossover/REPORT.md)

跨状态主对照仅取在两个状态都观察到成功和失败的任务：csv-json-jsonl-merger。辅助单状态任务 log-summary 的排名已单列。
[单状态全库评分](scores-single-state.npz) · [辅助召回编号和分数](audit-scores-single-state.json)
