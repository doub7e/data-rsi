# 控制一致开头和回复长度后的重复 think 全库归因

A 在同一 benchmark 前缀和相同生成首两个 token 的样本内作差。给共用开头一个相同的局部系数后，它严格抵消。其余 token 每条仍按原始回复长度归一。
B 在相同前缀和相同开头内，只看全回复 token 个数做配对。长度比上限 1.20，先让可配对样本数最多，再让配对长度差最小。每对用同一个长度均值做分母。

相同前缀和相同开头的已存梯度重放最大相对差异 0.013。在对照中把共用部分固定为同一个梯度，因此逻辑上精确相消。曲率重算使用全部 19,968 个原训练 turn。

| 比较 | 范围 | 梯度余弦 | 全库排名 Spearman | Top20重合 |
| --- | --- | ---: | ---: | ---: |
| A:fresh_even ↔ A:fresh_odd | full | +0.6769 | +0.5723 | 2 |
| A:fresh_even ↔ A:fresh_odd | later_tags | +0.9583 | +0.9366 | 9 |
| A:fresh_even ↔ A:fresh_odd | body | +0.3262 | +0.3012 | 0 |
| A:fresh_even ↔ A:fresh_odd | post_thought | +0.3574 | +0.3249 | 2 |
| B:fresh_even ↔ B:fresh_odd | full | +0.5739 | +0.4983 | 0 |
| B:fresh_even ↔ B:fresh_odd | later_tags | +0.9392 | +0.9232 | 10 |
| B:fresh_even ↔ B:fresh_odd | body | +0.2749 | +0.2627 | 1 |
| B:fresh_even ↔ B:fresh_odd | post_thought | +0.2194 | +0.1884 | 1 |
| A:archive_overlap ↔ A:fresh_overlap | full | +0.8823 | +0.7976 | 4 |
| A:archive_overlap ↔ A:fresh_overlap | later_tags | +0.9285 | +0.9116 | 14 |
| A:archive_overlap ↔ A:fresh_overlap | body | +0.7240 | +0.6093 | 6 |
| A:archive_overlap ↔ A:fresh_overlap | post_thought | +0.5121 | +0.5171 | 13 |
| B:archive_overlap ↔ B:fresh_overlap | full | +0.8731 | +0.7905 | 4 |
| B:archive_overlap ↔ B:fresh_overlap | later_tags | +0.9491 | +0.9357 | 14 |
| B:archive_overlap ↔ B:fresh_overlap | body | +0.6731 | +0.5713 | 5 |
| B:archive_overlap ↔ B:fresh_overlap | post_thought | +0.4202 | +0.4372 | 8 |
| A:fresh ↔ B:fresh | full | +0.9911 | +0.9800 | 16 |
| A:fresh ↔ B:fresh | later_tags | +0.9997 | +0.9995 | 19 |
| A:fresh ↔ B:fresh | body | +0.9827 | +0.9703 | 15 |
| A:fresh ↔ B:fresh | post_thought | +0.9861 | +0.9819 | 19 |
| A:fresh_double_open ↔ A:fresh_reopened | full | +0.5319 | +0.4416 | 2 |
| A:fresh_double_open ↔ A:fresh_reopened | later_tags | +0.6132 | +0.5506 | 4 |
| A:fresh_double_open ↔ A:fresh_reopened | body | +0.5111 | +0.4033 | 1 |
| A:fresh_double_open ↔ A:fresh_reopened | post_thought | -0.1049 | -0.0301 | 1 |

## A:fresh

| 前缀 | 相同开头 | A 组正/负或 B 配对数 |
| --- | --- | --- |
| bash-log-processor-fix--s02--c003 | [151667, 271] | 24/20 |
| fix_async_worker_queue--s02--c005 | [151667, 40] | 8/5 |
| fix_async_worker_queue--s02--c005 | [151667, 785] | 26/9 |
| jsonl-aggregator--s04--c003 | [151667, 198] | 2/7 |

| 分数范围 | 前十训练 turns |
| --- | --- |
| full | 1443, 14230, 2085, 18888, 7893, 890, 4367, 1728, 13827, 10788 |
| later_tags | 7893, 1443, 890, 19657, 19499, 5776, 16852, 10641, 6634, 6471 |

## B:fresh

| 前缀 | 相同开头 | A 组正/负或 B 配对数 |
| --- | --- | --- |
| bash-log-processor-fix--s02--c003 | [151667, 271] | 20 |
| fix_async_worker_queue--s02--c005 | [151667, 40] | 5 |
| fix_async_worker_queue--s02--c005 | [151667, 785] | 9 |
| jsonl-aggregator--s04--c003 | [151667, 198] | 2 |

| 分数范围 | 前十训练 turns |
| --- | --- |
| full | 1443, 14230, 2085, 7893, 18888, 13827, 11438, 19657, 19699, 2625 |
| later_tags | 7893, 1443, 890, 19657, 19499, 5776, 10641, 16852, 6634, 19480 |

## A:format:monorepo-changelog-cli--s02--c003

| 前缀 | 相同开头 | A 组正/负或 B 配对数 |
| --- | --- | --- |
| monorepo-changelog-cli--s02--c003 | [151667, 271] | 27/18 |

| 分数范围 | 前十训练 turns |
| --- | --- |
| full | 6105, 10060, 12542, 18202, 8995, 16753, 18572, 6833, 14953, 1393 |
| later_tags | 4778, 1443, 10788, 6194, 7617, 5636, 14953, 3295, 7618, 19359 |

[实际配对与长度](opening-plan.json) · [原始召回与各分量](head-evidence.json) · [稳定性](stability.json)
