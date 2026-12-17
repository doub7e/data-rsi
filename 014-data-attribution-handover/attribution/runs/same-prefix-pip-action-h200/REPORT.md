# 同一 pip 故障前缀的完整回复与首个实际动作

使用同一批预先固定的 96 条原生完整回复。首个有意义的 shell 命令在原 JSON 命令字段的 token 上定位。两侧均使用同一取法。
三种方式分别给完整回复全部 token 权重、给命令 token 原本在完整回复的权重、以及直接在命令自身 token 内取平均。

| 方式 | 独立批梯度 cosine | 全库 Spearman | 共同前20 |
| --- | ---: | ---: | ---: |
| full | 0.3944 | 0.3539 | 2 |
| action_original_denominator | 0.5313 | 0.5713 | 3 |
| action_mean | 0.6937 | 0.7214 | 8 |

[全库原始头尾训练 turn](retrieval.json)
