# LoRIF · 误读日程括号备注的同前缀自然回复 · H200

The parser-accepted next action locally chooses a word in the comment as the Alice interval end. The opposite label extracts all four official date pairs correctly. Ungraded actions, rejections and truncation are retained.

全库 19,968 个训练样本，2 个有两侧行为的前缀，共用 35 条回复。先在各前缀内对两侧分别平均，再给每个前缀同等权重。

分组方法为 preassigned disjoint seed cohorts on their common exact prefixes。分成两组后都有正负样本的前缀数是 2。

| 前缀 | 总数 | 行为出现 | 行为未出现 | 其他 |
|---|---:|---:|---:|---:|
| s03-c006 | 64 | 12 | 6 | 46 |
| s04-c007 | 64 | 8 | 9 | 47 |

| 范围 | 两组梯度 cosine | 全库名次 Spearman | 两组同在前20 | 两组同在后20 |
|---|---:|---:|---:|---:|
| full | 0.0013129442227125785 | 0.0010927949603480797 | 0 | 2 |
| first_two | -0.954895378211983 | -0.9164854442019298 | 0 | 0 |
| opening | -0.5311985585210299 | -0.42051217727240237 | 0 | 0 |
| after_opening | 0.051618326573789494 | 0.023648129525978407 | 0 | 2 |

逐侧分数和对应原始训练轨迹保存在 [retrieval.json](retrieval.json)。
