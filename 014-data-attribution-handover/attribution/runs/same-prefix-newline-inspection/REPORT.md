# 同一随机种子下只改换行的三对生成

每个任务按预先固定规则，选择种子最小、两条都自然结束、只有双换行会在头 32 个 token 内重开的配对。下表用于阅读具体例子。更大规模的验收另有登记。

| 任务 | 种子 | 条件 | 第二个开标记位置 | 原版 Harbor 解析 | 工具命令数 |
|---|---:|---|---:|---|---:|
| bash-log-processor-fix | 521206000 | one_lf | 75 | repeated_rejection | 0 |
| bash-log-processor-fix | 521206000 | two_lf | 4 | recovered | 1 |
| jsonl-aggregator | 521205002 | one_lf | — | recovered | 1 |
| jsonl-aggregator | 521205002 | two_lf | 4 | recovered | 1 |
| monorepo-changelog-cli | 521207000 | one_lf | 99 | recovered | 1 |
| monorepo-changelog-cli | 521207000 | two_lf | 2 | recovered | 1 |

每个配对的 [原始 token 解码和可见字段](pairs.json) 均可审阅。
