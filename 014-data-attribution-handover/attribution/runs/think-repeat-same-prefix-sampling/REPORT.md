# 同一 benchmark 前缀重采样重复 think

每条新采样的输入 token ID 逐项与原存档相同。固定模型、温度和输出上限，只改变种子。标签检查使用原始 completion token。
阳性是至少两个生成的开标签。阴性要求一个开标签、一个闭标签和非空正文。主分析只用自然结束的回复，截断单列。

| 前缀 | 批次 | 重复且结束 | 正常且结束 | 其他且结束 | 截断 |
| --- | --- | ---: | ---: | ---: | ---: |
| monorepo-changelog-cli--s02--c003 | archive | 13 | 0 | 0 | 3 |
| monorepo-changelog-cli--s02--c003 | fresh | 45 | 0 | 0 | 3 |
| bash-log-processor-fix--s02--c003 | archive | 8 | 6 | 0 | 2 |
| bash-log-processor-fix--s02--c003 | fresh | 24 | 20 | 0 | 4 |
| jsonl-aggregator--s04--c003 | archive | 8 | 5 | 0 | 3 |
| jsonl-aggregator--s04--c003 | fresh | 32 | 7 | 0 | 9 |
| fix_async_worker_queue--s02--c005 | archive | 12 | 2 | 0 | 2 |
| fix_async_worker_queue--s02--c005 | fresh | 34 | 14 | 0 | 0 |

[冻结前缀与种子](replay-plan.json) · [逐条原始文件、标签和哈希](sample-evidence.json)
