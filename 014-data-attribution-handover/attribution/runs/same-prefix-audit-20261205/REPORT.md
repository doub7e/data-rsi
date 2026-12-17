# 同一段输入重跑，能不能找到对应的训练数据

这次选了三个在基准测试里实际发生过的行为。让同一个模型看同一段历史，仅换随机种子重跑。先找到确实出现两种行为的回复，再看哪条训练数据的梯度与两种回复的差别有关。最清楚的一组是重复输出思考标签。换一批随机种子后，它找回了很多同样的训练样本，但排名靠前的训练回复里，实际重复开标签的例子是零。日期错误没有得到稳定的训练排名。pip 得到了较稳定的命令排名，识别残留安装记录的具体判断还没有分离出来。

## 实验一 · 为什么反复输出 <think>

### 实际拿什么来比较

Bash 日志处理任务里，我把模型停在工具刚拒绝上一条回复的位置，完整保留了前面的输入。下面是实际算分用的一对回复的开头。

**s35，重复开。**

```text
<think>

<think>I need to be very careful with JSON escaping.
```

**s26，只开一次。**

```text
<think>

I need to be careful with the JSON escaping.
```

两条的 3,540 个输入 token 完全相同。输出同样先生成开标签和两个换行。s35 在第 3 个位置又开了一次，第 71 个位置才关上。s26 只在第 48 个位置关上。这一对算分时，s35 只取第 3、71 个位置，s26 只取第 48 个位置。按各回复实际生成的顺序预测这些标签，所以前面的文字仍是模型看到的上下文。 [s35 原始记录](../think-repeat-same-prefix-sampling/samples/bash-log-processor-fix--s02--c003/s35.json) · [s26 原始记录](../think-repeat-same-prefix-sampling/samples/bash-log-processor-fix--s02--c003/s26.json)

我分别算模型在这些位置预测实际标签的损失对参数的梯度，然后用重复开的梯度减去只开一次的梯度。例如这两条分别长 468 和 464 个 token，两侧都除以 466。这个差就是这里送进 LoRIF 的查询。LoRIF 给全部 19,968 条训练轮次评分，正分表示按这套近似，在这条训练数据上更新模型，倾向于令重复那一侧相对更容易生成。

一开始也试了给整条回复算损失。最初榜首 5776 的分数有 90.5% 来自开头两个 token。因为整条回复的分母不同，完全相同的开头也能有不同的权重。所以重算时先在同样的开头内做配对，较长的回复最多是较短的 1.2 倍，再单看后续的开闭标签。Bash 和异步队列的第一批重跑共生成 96 条，实际配成 34 对。同样两个输入的第二批共生成 128 条，配成 32 对。换种子后，两批算出的方向很接近，余弦为 0.978，各自榜单的前 20 重合 14 条。 [怎么配对及独立复验](../think-repeat-heldout-attribution/REPORT.md)

### 排名前三的训练数据实际写了什么

下面是控制开头和长度后，把有正反对照的三个前缀合起来排出的榜单。

| 训练编号 | 模型当时看见的反馈 | 实际训练回复的思考原文摘录 | 后来发生了什么 |
| --- | --- | --- | --- |
| 第 1 名 7893 | 工具说缺少 `analysis`、`plan` 和 `commands` | “I need to provide a clean JSON response without any extra text before or after it.” | 回复下达读取 Python 文件的命令，工具带警告接受。 |
| 第 2 名 1443 | 工具把 Python 字典当成了 JSON，报字段名引号错误 | “I need to provide a proper JSON response without any extra text.” | 重写结构化回复，工具带警告接受文件读取。 |
| 第 3 名 890 | 工具在这条轨迹里第一次拒绝回复，原因是缺少上述三个字段 | “I need to provide a proper JSON response without any extra text before or after.” | 接下来运行 `ls` 和 `find` 查找文件，工具带警告接受。 |

**这三条训练回复都只有一对 `<think>…</think>`。重复开标签出现了 0 次。** 新种子复验里 890 排第 1。它的思考文字贡献了 +0.116，整条训练回复得 +0.115，开闭标签本身的贡献接近零。 [前三名原文、前后工具回执和分数](../think-repeat-common-opening-control/READBACK.md) · [训练回复逐段算分](../think-repeat-top-training-regions/REPORT.md)

榜尾 12578 也写了几乎同样的“提供干净 JSON”，也收到缺字段的回执。它之前已经经历了三次警告。把 7893 和 12578 的思考文字互换，保留各自此前的对话和同一条实际命令，分数仍明显随此前的对话走。保留每条训练样本的梯度时用的压缩方式也会影响个别符号。保留更多梯度信息以后，7893 从正变负，890 始终为正。这些结果把线索指向**当时发生了什么，以及模型是怎么接着想的**。它们没有证明训练这条数据会使模型重复开标签。 [互换文字与压缩检查](../think-repeat-training-rank-sweep/REPORT.md)

### 截图里的两个开头单独做了什么

截图对应的 monorepo 输入里，45 条正常结束的回复最后都重复开过标签。头两个 token 相同，27 条第三个 token 又输出 `<think>`，18 条第三个 token 输出 `</think>`，随后再开。于是另做一组查询。同样的输入，同样的头两个 token，只比较第三个位置预测 `<think>` 和预测 `</think>` 的损失梯度。它和自然回复中这一分支的后续标签榜，前 20 重合 19 条。两种算法的第一名都是 **4778**。

4778 听到“缺少三个 JSON 字段”之后写了一个正常闭合的思考块，原句是 “I need to provide a clean JSON response without any extra text before or after it. Let me format this correctly.” 然后发出两条读 Python 文件的命令。实际工具带警告接受。这个榜首也只开了一次。 [截图对照与排名](../same-prefix-think-newline-token-h200/TOKEN-READBACK.md) · [4778 的实际训练内容](../same-prefix-think-newline-token-h200/third-token/retrieval.json)

### 重复标签究竟有多大影响

另做了生成干预。固定原输入和第一个开标签，第二个 token 强制取单换行或双换行，两个条件用相同的 64 个种子。截图任务中，前 32 个输出 token 内重开的次数从 **2/64 到 64/64**。所以换行确实改变了模型接下来怎么生成。把 384 条输出交给原来的工具解析器，单、双换行的命令接受数在 Bash 是 4、4，在 JSONL 是 52、44，在 monorepo 是 36、42，都是每侧 64 条。完整任务成绩还未测。 [换行干预](../same-prefix-think-newline-intervention/TIMING.md) · [工具解析](../same-prefix-think-newline-harbor/REPORT.md)

也把同一批查询在 B300 上重新算了一遍，改为给 9,437 条完整训练轨迹打分。两批独立种子的前 20 重合 10 条。890 那条所在的完整训练轨迹排第 8,963。把同一轨迹的 20 条 H200 回复汇总以后，分数也已经转负。因此这里能具体指出 890 这条回复，对整条轨迹就要另看。 [整轨迹验证](../think-repeat-controlled-b300/REPORT.md)

## 实验二 · 把括号备注当成日期

我选它是因为错误在哪里清楚，且只修这一处，原题的测试断言就从通过 1/6 变为 6/6。固定输入里有 `UNAVAILABLE: 2025-01-01 to 2025-06-15 (School semester)`。实际生成的 s05 用 `parts[-2]` 得到 `(School`。同输入的 s02 找到 `to`，用 `parts[to_idx+1]` 得到 `2025-06-15`。我比较了这两类自然回复，也单独用实际取结束日期的那段代码算分，看看能否找到教模型用错位置的训练例子。 [误读回复](../schedule-same-prefix-sampling/samples/s03-c006/s05.json) · [正确回复](../schedule-same-prefix-sampling/samples/s03-c006/s02.json)

只看取日期代码时，第一名 **9320** 的实际训练目标是在已有 99 项测试通过后，增加一项边界测试。它的分数主要来自命令里 `return 'oob'` 附近几个 token。第三名 **16478** 倒是写了 `lines[i-1]`，但单独量这一段时贡献接近零，其他命令文字贡献才大。两条都没有把括号备注当日期。用完全相同的输入再生成一批，前 20 只重合一条，上一批最后一名在新批变成第一。**目前这个查询没有找到可复现的训练线索。** [两批排名和真正的榜首](../schedule-same-prefix-h200/SUMMARY.md) · [训练样本逐段得分](../schedule-same-prefix-local-training-parts/REPORT.md)

## 实验三 · 看到 pip 文件缺失，仍直接运行安装

选它是因为安装命令可以表面成功，而同一解释器依然不能导入 pip。原题对照中，先移开残留安装记录再运行安装能通过测试。直接重试仍失败。

实际排序用的是同一段 s03 输入下的 **96 条回复**。一边是 48 条保留残留安装记录、直接运行 pip 自带安装命令的回复，另一边是 48 条做其他可判定动作的回复。真正用于排名的一对里，`s02` 的首条命令是 `python -m ensurepip --upgrade`，`s166` 的首条命令是 `ls -la /usr/local/lib/python3.13/site-packages/pip-26.2.2.dist-info/`，随后又查了 pip 文件。两条都看见模块文件缺失，一条直接安装，一条先调查。 只有一条对照回复明确先处理了正确的残留记录。这里主要比较模型会直接安装，还是采取其他动作。另一段历史中确实有同一个输入下的两条回复，一条直接重试，另一条先处理残留记录再运行同一命令。这两条用来展示行为差别。 [实际排名的 96 条回复](../same-prefix-pip-action-panel/query-pack.json) · [s02 原始回复](../same-prefix-pip-sampling-extra/samples/broken-python-s03-c018/s02.json) · [s166 原始回复](../same-prefix-pip-sampling-extra/samples/broken-python-s03-c018/s166.json) · [另一段历史里确实采取不同修法的两条回复](../same-prefix-pip-heldout/REPORT.md)

把评分范围缩到第一个实际命令，独立两批的前 20 从重合 2 条变成重合 8 条。命令榜第 1 **1385** 实际只是读了 `userinfo.py` 末尾。第 2 **3182** 和第 5 **7692** 在不同训练轨迹里都运行同一条 `python -m pytest …/test_base.py -v`，真实测试通过。后三名最负的例子包括 **16569**，它发现 mypy 真的缺失，用可工作的 pip 安装成功。再把命令的启动部分和后续参数分开，启动部分与完整命令榜的排名相关为 0.330，后续部分为 0.933。**有稳定的命令信号，尚未找到示范“看到残留安装记录却继续重试”的榜首训练样本。** [实际头尾训练样本](../same-prefix-pip-action-h200/READBACK.md) · [命令两部分各自的原文和排名](../same-prefix-pip-wrapper-h200/READBACK.md)

## 目前能下什么结论

同一输入重新生成再做差，**对有清晰分岔点的输出行为，可以得到可复现的训练样本排名**。截图的第三个 token 是这一轮最扎实的例子。重复标签的榜首没有重复标签，日期榜单换种子后大幅变动，pip 的稳定部分主要是命令及其参数。把稳定的召回当成排查线索是有用的。要判断哪条训练数据真的让模型更常犯错，还需要改变这些数据的训练权重或做匹配对照训练，再用原输入重测。

[在页面上展开真实回复与训练样本](REVIEW.html)

[完整的原统计记录与实验链接](TECHNICAL-NOTES.md)
