# LoRIF · 同一日程日期错误 s03 独立种子复采 · H200

The parser-accepted next action locally chooses a word in the comment as the Alice interval end. The opposite label extracts all four official date pairs correctly. Ungraded actions, rejections and truncation are retained.

全库 19,968 个训练样本，1 个有两侧行为的前缀，共用 59 条回复。先在各前缀内对两侧分别平均，再给每个前缀同等权重。

分组方法为 preassigned disjoint seed cohorts on their common exact prefixes。分成两组后都有正负样本的前缀数是 1。

| 前缀 | 总数 | 行为出现 | 行为未出现 | 其他 |
|---|---:|---:|---:|---:|
| s03-c006 | 128 | 40 | 19 | 69 |

| 范围 | 两组梯度 cosine | 全库名次 Spearman | 两组同在前20 | 两组同在后20 |
|---|---:|---:|---:|---:|
| full | 0.17695903094018048 | 0.16599541379116142 | 2 | 0 |
| first_two | -0.9971896698496927 | -0.9863819455409848 | 0 | 0 |
| opening | 0.28048568012279673 | 0.2516771097848195 | 4 | 5 |
| after_opening | 0.15615369255214162 | 0.15728656967994165 | 4 | 0 |

逐侧分数和对应原始训练轨迹保存在 [retrieval.json](retrieval.json)。

## 同一 s03 原批次与独立新批次

这里把原批次单独的 s03 分数与新 s03 分数对照。前缀和训练库相同，随机种子严格不重合。原批次用 18 条已判定回复，新批次用 59 条。

| 损失范围 | 全库 Spearman | 前 20 重合 | 后 20 重合 |
| --- | ---: | ---: | ---: |
| full | +0.0720 | 1 | 0 |
| first_two | -0.9537 | 0 | 0 |
| opening | -0.1307 | 1 | 1 |
| after_opening | +0.1029 | 1 | 0 |

## 跨批次头部样本

首个同前缀批次和新批次的前 20 只有 turn 7240 重合，排名从 5 到 19。它收到真实 `ImportError` 后搜索 `RequestValidator` 的定义，再读包的导出文件。工具回执给出了实际位置。能观察到的共同点是发现位置取错后再去查正确位置。

新批第 1 的 turn 7617 原先排最后，分数从 −0.202 变为 +0.138。它是在任务刚开始时列出目录，准备找签名函数。新批第 2 的 turn 20107 从倒数第 2 升到第 2，原训练动作只给正在显示内容的终端发送 `q`。排第 3 的 turn 17245 从 +0.0115 升至 +0.0351。它看到嵌套引号引起的 `SyntaxError`，用更简单的测试输出改写命令，随后工具确实打印了预期的偏移量。

## 首两个 token 的异常余弦

新批 A 的两侧 31 条已判定回复全都以 `<think>` 和一个换行开始。以各自完整回复长度为分母时，这个相同的首两 token 损失仍被赋予不同权重。其坏侧减好侧系数为 +3.93×10⁻⁵。若只按首两个 token 的公共分母计算，A 两侧恰好抵消。

新批 B 只有 2 条坏侧以 `<think>` 和 `The` 开始，其余两侧都是 `<think>` 加一个换行。保存于 [长度与开头 token 的逐组统计](opening-length-diagnostic.json) 的结果解释了为什么首两 token 的极端负余弦不能作为日期行为的证据。去掉前 12 个 token 后内部仍有弱同向性，跨批次前 20 也只重合 1 条。
