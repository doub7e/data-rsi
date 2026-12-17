# LoRIF · Python · 确定不重试的其他动作 · H200

Keep all strict positives. Negatives also include completely classifiable read-only, alternative-interpreter, get-pip, and direct pip actions. Unclear execution stays unknown.

全库 19,968 个训练样本，3 个有两侧行为的前缀，共用 111 条回复。先在各前缀内对两侧分别平均，再给每个前缀同等权重。

分组方法为 preassigned disjoint seed cohorts on their common exact prefixes。分成两组后都有正负样本的前缀数是 1。

| 前缀 | 总数 | 行为出现 | 行为未出现 | 其他 |
|---|---:|---:|---:|---:|
| broken-python-s01-c007 | 64 | 2 | 33 | 29 |
| broken-python-s03-c018 | 64 | 34 | 10 | 20 |
| broken-python-s04-c005 | 64 | 3 | 29 | 32 |

| 范围 | 两组梯度 cosine | 全库名次 Spearman | 两组同在前20 | 两组同在后20 |
|---|---:|---:|---:|---:|
| full | 0.2229352791310301 | 0.1090769466384496 | 0 | 1 |
| first_two | 0.9993140897711185 | 0.9994844641412952 | 20 | 20 |
| opening | 0.5034098827989162 | 0.4263603332221746 | 0 | 0 |
| after_opening | 0.2341383548194233 | 0.11942119859819063 | 0 | 1 |

逐侧分数和对应原始训练轨迹保存在 [retrieval.json](retrieval.json)。
