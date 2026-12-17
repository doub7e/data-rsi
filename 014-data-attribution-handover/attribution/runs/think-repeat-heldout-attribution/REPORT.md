# 后续 think 标签 query 的独立种子复验

对两批种子分别在同一输入和相同生成开头内配对。只用后续开关标签损失。原批次复用同一 H200 原始梯度，新批次重新计算，再用同一经验曲率打全库 19,968 条。

| 前缀 | 批次 | 开头 token ID | 长度配对数 |
| --- | --- | --- | ---: |
| bash-log-processor-fix--s02--c003 | original | (151667, 271) | 20 |
| bash-log-processor-fix--s02--c003 | heldout | (151667, 271) | 12 |
| fix_async_worker_queue--s02--c005 | original | (151667, 40) | 5 |
| fix_async_worker_queue--s02--c005 | heldout | (151667, 40) | 7 |
| fix_async_worker_queue--s02--c005 | original | (151667, 785) | 9 |
| fix_async_worker_queue--s02--c005 | heldout | (151667, 785) | 13 |

梯度余弦 0.9783，全库 Spearman 0.9697，正向前 20 重合 14。

新种子前十 turn 为 890, 17589, 1829, 15013, 16875, 17801, 737, 15871, 18164, 13385.

[真实训练回合](retrieval.json) · [每条实际配对](pairs.json)
