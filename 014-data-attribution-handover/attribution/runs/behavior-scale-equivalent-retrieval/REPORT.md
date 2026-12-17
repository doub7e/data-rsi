# 同程序换 shell 写法后，能否找回同样写法的训练 turn

H200 索引含 19,968 个 turn。其中 19,936 个有可辨识的动作 JSON，622 个带 Python heredoc。使用 6 题 15 个受控上下文产生的 query，对这批已有训练 turn 验证检索。

| Query 范围 | heredoc AUC | 正向 / 负向 / 长度匹配随机的前 12 命中 |
|---|---:|---|
| 完整回答 | .581 | 11 / 1 / 0 |
| 命令局部 | .588 | 10 / 0 / 0 |
| shell 标记 | .625 | 12 / 0 / 0 |
| Python 程序字面内容 | .483 | 2 / 1 / 1 |

shell 标记 query 的正向前两名 turn 13696 与 3173 都实际使用 python3 heredoc；负向前两名 16207 与 1096 都包含 python3 -c。程序字面内容 query 的正向第一名反而使用 python3 -c。这个比较将可检索的信号缩小到了命令的包装形式。

[逐组统计](rank-review.csv) · [限定在 Python 调用内部的对照](../behavior-scale-python-specificity/REPORT.md)

两次评分的分片顺序与共享标签文件中的 19,968 个 turn ID 已逐一核对一致。[完整训练 turn 标签](../behavior-scale-retrieval/corpus-labels.jsonl)
