# LoRIF · TB-dev-v2 CSV 合并题的关键 turn 归因

这次没有找到可以直接解释或修复本题失败的高排名训练 turn。三个
query 和成功减失败对比的前三名都是读取或搜索代码。最接近的样本
涉及另一种“先处理特殊分支，再走通用分支”的修复，只有较弱的机制相似性。

## 已确认的轨迹与 query

题目是 TB-dev-v2 的 `csv-json-jsonl-merger`。使用
OpenThinkerAgent-8B-ColdStartSFTForRL、Terminus-2 JSON 和 RunAI 沙箱。
为了避免 Harbor 的依赖下载延迟，agent 结束后直接在原沙箱运行
v2 固定版本中的两条原始断言，核对测试文件 SHA-256 和 pandas 2.3.3。
当时获得两条通过、一条失败。独立的 Harbor 标准 verifier 尝试和异常
留在 rollout 记录中。这里没有用模型的自报完成状态标注结果。

| 轨迹 | 结果 | 关键 step | 选择依据 |
|---|---|---:|---|
| r001 | 失败 | 3 | 直接转置并拼接嵌套资料，未取出 `other_info.phone`，用整行去重。运行产出 23 行，原断言因行数不匹配而失败。 |
| r002 | 通过 | 4 | 前一版因硬编码列数触发 `ValueError`。这步显式取 email、嵌套 phone 和 status，再按 email 去重，产出正确的 20 行。 |
| r004 | 通过 | 10 | 前几版先丢掉 `other_info` 再取 phone，反复触发 `KeyError`。这步先读取嵌套 phone，再选择列和按 email 去重。 |

在看分数前冻结这三条 query。每条回放到目标 assistant turn，保留该
turn 的 reasoning，使用与索引一致的 H200、BF16、FlashAttention 2、
qwen3_nothink 模板和目标 token 平均 NLL。三个 replay 分别为 3,673、
5,341 和 9,577 token，其中监督 token 为 698、665 和 472。

## 曲率与排名范围

使用 H200 保留的全部 19,968 个独立 turn 估算逐层曲率，覆盖 252 个
投影层。每层使用 LoRIF 的 rank-128 尾部修正和均值迹 damping。
索引的 19,968 个 turn 来自 976 条不同的源轨迹，这些源轨迹全部
标为 SWE-smith。所保存的 turn 占原始 205,393 个 turn 的 9.72%。

正分表示提高训练 turn 的权重，预计会降低 query 目标的 NLL。
因此失败 query 的正分表示更支持那个失败动作。对比项将两条修复
query 的分数取平均，再减去失败 query 的分数。这些 query 来自不同
上下文，对比只作描述性线索。

## 定性检查

检查了三个 query 和对比项的正负各 12 条及随机对照各 8 条。
每个分数方向按源轨迹去重。随机对照按训练 turn 的监督长度和前缀
长度匹配。合计 128 个位置、98 个不同的 turn。下表列出具有代表性的例子。

| 排名 | 训练 turn | 实际动作与判断 |
|---|---|---|
| 失败正向 #1，修复对比负向 #1 | 10607 · `swesmith-00591` | 读取 Python 仓库的源码，尚未修改。与表格拼接或按键去重未见直接关系。 |
| 失败正向 #2，r002 修复正向 #2 | 14952 · `swesmith-00806` | 读取 Tenacity 源文件。同一个只读 turn 同时支持失败与成功 query，区分度很弱。 |
| r004 修复正向 #1 | 18827 · `swesmith-01048` | 读取 Redbot 的命令代码。和这次修复没有可指出的共同逻辑。 |
| 修复对比正向 #1 | 123 · `swesmith-00009` | 检查另一项软件修复涉及的 validator 源文件。实际动作仍是只读。 |
| r004 修复正向 #7，修复对比正向 #7 | 17373 · `swesmith-00941` | 修改字段校验的分支顺序，先处理特殊默认值，再进行一般类型检查。与 r004 都涉及处理顺序，属于弱类比，未体现嵌套数据抽取、按 email 合并或按键去重。 |
| r002 修复随机对照 #3 | 13878 · `swesmith-00739` | 直接修正解析器的错误消息格式，能够体现通用调试，也与本题的数据合并无关。 |

三个单 query 和对比项各自的正向前三都只是代码阅读或搜索。随机对照
也多是只读定位。已读的高分项目里，未见直接对应整行去重错误、嵌套
字段展开或按业务键合并的例子。高分有时反映的是和终端任务共有的
交互形式，现有结果不足以区分这点与真正的训练影响。

Damping 翻倍后，四组的每个符号方向在前 20 个原始 turn 上保留
18–20 项。与未预条件的 dot product 相比，重合只有 0–7 项，说明
这次曲率估算确实改变了排序。排序对这次 damping 改动较稳定，并未
带来清晰的机制匹配。

本次只进行主观审查，没有训练干预。结论适用于这个题目和当前保留的
SWE-smith 子集，无法判断未索引的训练数据中是否存在直接相关样本。

- [TB-dev-v2 题目来源](https://huggingface.co/datasets/open-thoughts/OpenThoughts-TB-dev-v2/tree/c30d468580d160141026738c6ecf986ff87cb29e/csv-json-jsonl-merger)
- [LoRIF](https://arxiv.org/pdf/2601.21929)
- [固定 query 及原轨迹路径](query-plan.json)
- [训练 turn 行号、分数和看板样本位置](candidate-manifest.json)
- [逐层 curvature](curvature-summary.json)

三个已验证 case 完成归因和主观审查后，停止了补充 rollout 并保留其已有轨迹、日志和 verifier 状态。部分标准 Harbor 尝试卡在依赖安装或超时。本报告使用完成轨迹时原始断言的直接结果。
