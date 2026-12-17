# H200 跨题错误梯度平均

使用过早宣布完成的实际响应。每个 response 的完整当前 turn 做
qwen3_nothink 平均 token NLL，使用归档的当前目标文本（pandas 的独立 reasoning 字段差异见文末）。H200 保留索引的
19,968 个训练 turn 各自进入 curvature 估计。

主 query 对 pandas-etl 一条和 iris 两条按题等权，权重为
pandas 1/2、iris 各 1/4。另加历史 CSV 错误作为第三题，仍按题等权。
`log-summary` 在输出和独立期望计数一致之后宣布完成，作为格式对照。

| Query | 与正常完成对照的正向 top-20 重合 |
|---|---:|
| 两题错误平均 | 14/20 |
| 三题错误平均（含历史 CSV） | 11/20 |

两个平均的最高分都落在 `turn 18827`，实际动作是读 Redbot 的源码。
两题平均第二、三名分别读取 Tenacity 模块，两条也是正常完成对照的
正向前二。人工复查前列时，未找到明确看到失败证据后仍宣告完成的 turn。
这批排名主要提供了终端行为相似的样本，行为特异性较弱。

复核发现 pandas 原始响应在独立 reasoning 字段与正文内嵌的推理末尾有分歧。归因使用正文结尾的完成声明，独立字段提出还要检查一次的结尾未进入监督目标。详细比较见[机制复查](../completion-mechanism-review/REPORT.md)。
