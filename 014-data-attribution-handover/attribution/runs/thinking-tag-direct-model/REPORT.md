# 不通过 vLLM 的直接原始模型采样

原样送入已保存的 prompt IDs，每份输出最多 192 个 token。Transformers 自己采样，全程不调用服务器、reasoning parser、工具执行或文本拼接。

| 模型 | 前缀 | 样本 | 第一次闭合前连开 | 空块后重开 | 闭合后重开 |
|---|---|---:|---:|---:|---:|
| coldstart | monorepo-changelog-cli--s02--c003 | 4 | 3 | 1 | 2 |
| coldstart | bash-log-processor-fix--s02--c002 | 4 | 2 | 2 | 2 |
| coldstart | pandas-etl--s04--c003 | 4 | 1 | 0 | 1 |
| base | monorepo-changelog-cli--s02--c003 | 4 | 0 | 0 | 0 |
| base | bash-log-processor-fix--s02--c002 | 4 | 0 | 0 | 0 |
| base | pandas-etl--s04--c003 | 4 | 0 | 0 | 0 |

## 截图 s05 的标签在独立前向中的条件概率

| 模型 | 生成位置（从0起） | 原始 ID | 概率 | 排名 |
|---|---:|---:|---:|---:|
| coldstart | 0 | 151667 | 100.000% | 1 |
| coldstart | 2 | 151667 | 58.597% | 1 |
| coldstart | 64 | 151668 | 97.459% | 1 |
| coldstart | 66 | 151667 | 93.661% | 1 |
| coldstart | 68 | 151667 | 99.764% | 1 |
| coldstart | 98 | 151668 | 75.876% | 1 |
| coldstart | 100 | 151667 | 91.353% | 1 |
| coldstart | 102 | 151667 | 99.984% | 1 |
| coldstart | 166 | 151668 | 93.875% | 1 |
| base | 0 | 151667 | 100.000% | 1 |
| base | 2 | 151667 | 0.000% | 20 |
| base | 64 | 151668 | 0.000% | 41 |
| base | 66 | 151667 | 0.000% | 415 |
| base | 68 | 151667 | 0.000% | 230 |
| base | 98 | 151668 | 0.174% | 7 |
| base | 100 | 151667 | 0.000% | 189 |
| base | 102 | 151667 | 0.000% | 107 |
| base | 166 | 151668 | 0.040% | 6 |

## 只改同一个 monorepo prompt 中的三个历史 token

| 模型 | 条件 | 样本数 | 第一次闭合前连开 | 空块后重开 | 闭合后重开 |
|---|---|---:|---:|---:|---:|
| coldstart | drop_leaked_opens | 4 | 0 | 4 | 4 |
| coldstart | drop_nearby_whitespace | 4 | 3 | 1 | 2 |
| base | drop_leaked_opens | 4 | 0 | 0 | 0 |
| base | drop_nearby_whitespace | 4 | 0 | 0 | 0 |

原样本的条件概率与自然生成分别报告。不同后端的抽样和数值实现可能不同，重复种子不要求生成完全相同。

[逐条实际 token、解码和 logits](evidence.json) · [事先固定的输入面板](panel.json)
