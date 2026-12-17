## 背景

实验目录：`/mnt/cvlab/scratch/cvlab/home/shuli/data-rsi/013-tmax-keyturn`。

方法（目标场景）：每道命令行题只有**一条失败的日志轨迹**，没有环境。一个 LLM（定位器，GPT-6.2 Sol）读整条轨迹，
给出至多一个 key turn K；然后策略模型（Qwen3.5-4B）从完全相同的前缀在 K 处重采样 8 个回复；另一个 LLM（打分器）
估计每个回复继续下去的通过概率；RL 只在 K 这一轮做（高于组均值的回复概率升高）。隐藏测试、续跑结果、审计结论只能
事后对照，不能进入定位/打分的输入。

现行定位 prompt 是 `prompts/localize-v5.md`（schema `prompts/localize-v5.schema.json`）。调用代码
`scripts/kt5.py`（`loc_invalid`、`train_rule`、`localize`），轨迹渲染 `scripts/keyturn.py::render(ep, budget=True)`
（每个 turn 标题里有“该轮之前剩余的秒数和上下文 token”，开头写了轨迹如何结束）。渲染好的轨迹在
`keyturn/episodes/epNNN.md`，v5 的定位结果在 `keyturn/keyturn-5/localize/p0/epNNN.json`（`output` 字段）。

问题：策略有“思考不停”的行为，即某一轮的推理逐句重复直到撞 16,384 token 输出上限，没有工具调用。
100 条失败轨迹里 9 条含 17 个这样的 turn（单个耗 82–176 秒，总预算 600 秒；并占 16,384 上下文 token，总预算
65,536）：

| 轨迹 | 轮数 / 结束方式 | 循环 turn | v5 的 kind / K |
|---|---|---|---|
| ep011 | 30 / 上下文耗尽 | 30 | wrong_decision / 5 |
| ep035 | 36 / 超时 | 3 | wrong_decision / 5 |
| ep041 | 28 / 上下文耗尽 | 23, 24, 25, 28 | not_finished / 无 |
| ep059 | 35 / 超时 | 34, 35 | not_finished / 无 |
| ep062 | 40 / 上下文耗尽 | 40 | wrong_decision / 2 |
| ep066 | 47 / 上下文耗尽 | 42, 47 | wrong_decision / 1 |
| ep072 | 30 / 超时 | 28 | wrong_decision / 8 |
| ep085 | 59 / 上下文耗尽 | 57, 59 | wrong_decision / 17 |
| ep098 | 50 / 上下文耗尽 | 37, 44, 50 | wrong_decision / 39 |

v5 定位器看到了这些循环（17 个里 11 个被列进 `faults`），但全部标 `blocks: no`，因为 v5 把 `blocks` 定义为
“单凭它测试会不会失败……`no`（it only cost turns, time or context）”，而第 4 步只允许从 `blocks` 为 yes/probably
的失误里选 K。所以循环 turn 永远选不中（0/17）。

用户的要求：方法要通用，**不能用针对循环的规则检测**；但“一直循环导致超时、耗完预算，那也是 critical 的”，
定位 prompt 应当能把这种 turn 选为 K。于是我写了 v6。

## 任务

审 `prompts/localize-v6.md`（schema `prompts/localize-v6.schema.json`）。和 v5 的全部差异用
`diff prompts/localize-v5.md prompts/localize-v6.md` 可以看到；要点：

1. `faults` 增加 `effect`（`requirement` | `budget`）和 `cost`（预算类失误消耗了多少，从 turn 标题算）。
2. `blocks` 对两类失误分别定义。预算类的定义是“以该失误开始时的工作状态为给定”：轨迹因轮数/时间/上下文耗尽而
   结束、还有必需的工作没做完、失误之前剩余预算按该策略此前的节奏够做完、失误之后不够 → `yes`；不清楚 →
   `probably`；消耗小、轨迹不是因耗尽结束、或即使没有它也做不完 → `no`。
3. `wrong_decision` 的定义加入“用掉了剩余工作所需的预算”；`not_finished` 收窄为“由许多不同的小步骤耗尽，
   没有哪一步突出”。
4. 第 4 步：不论 effect，从 yes/probably 的失误里选；反复出现的预算类行为取第一次出现的 turn。
5. 第 5 步的 `alternative`、`persistence` 各加一句预算类的读法。

请判断并回答：

A. **语义是否自洽**。requirement 类的 `blocks` 是“单凭它就足以失败（其余都对）”，budget 类是“以当时状态为
   给定，之前做得完、之后做不完”。两种定义放进同一个“yes 优先于 probably，再看证据强弱，平局取更早”的选择
   规则里，会不会在以下情形给出错误或不稳定的 K：(a) 之前已有未修复的 requirement 缺陷、末尾又有循环（ep011、
   ep062）；(b) 循环反复出现（ep041、ep098）；(c) 最后一轮因为上下文本来就快用完而被截断（不是这轮本身浪费）；
   (d) 早期循环（ep035 第 3 轮，之后还剩 461 秒）。
B. **会不会过度选中预算类失误**。100 条里 51 条是因预算耗尽结束的（64 轮上限 32 条、上下文 11 条、时间 8 条），
   其中多数是慢慢试错耗尽的。v6 现在的措辞（“a run of turns that repeat the same behaviour”“Many small
   detours of different kinds are not one fault”）够不够把这类轨迹留在 `not_finished`？
C. **与训练用途是否匹配**。K 处会重采样 8 个回复。已有数据：在 3 个日志里的循环 turn 上各重采样 8 次，24 个回复
   只有 1 个再次撞上限。也就是说循环在同一前缀上并不稳定复现。在这种 turn 上训练有没有意义？v6 的
   `alternative` / `persistence` / `rest` 三问对预算类失误问得对不对？（`train_rule`：有 K、无 prefix_blockers、
   alternative 和 persistence 不为 unlikely、rest 不为 low。）
D. **打分端的配套问题**（`prompts/score-v5.md`，回复渲染 `scripts/keyturn.py::reply_md`）：回复的渲染只写
   “在 16384 token 输出上限处被截断”“没有有效的工具调用，消耗一轮”，没有给这个回复耗了多少秒、多少上下文。
   已有两个例子：一个撞上限的回复得 0.070（组内并列最低，其余 0.11–0.14）；另一个 5,569 token、没有工具调用的
   回复得 0.221，高于组均值 0.185。要让打分反映预算消耗，最小的改动是什么？
E. **测试设计**。计划：v6 在全部 100 条上各跑一次（Sol，effort high），与 v5 第一遍对比。v5 自身的重复一致性
   很高（30 条重复：K 30/30 相同，训练与否 28/30 相同），所以差异可归因于 prompt。事后对照有
   `runs/diag-1/audit/audit.json`（71 条有审计的主因 turn）。请指出这个设计的缺陷，以及应当在看结果之前写下的
   判据。

## 已知信息

- 已确认：上表的数字；v5 的 kind 分布为 wrong_decision 81、not_finished 12、environment 4、unstated 3；v5 下
  59 条进入训练。
- 已确认：ep035 第 3 轮（循环）换成正常回复后续跑 4 次，0 次通过（该轨迹之后还有独立的 requirement 缺陷）。
- 代码约束：`loc_invalid` 要求“当且仅当 failure_kind == wrong_decision 时给出 key_turn”；schema 走
  `--output-schema`（严格模式，所有属性必填）。

## 约束

- 只读，不要改文件，不要调用任何模型 API，不要跑 GPU。
- 不要建议基于规则的循环检测（finish_reason、重复率等），也不要建议恢复“三个候选 turn 再选一个”的做法
  （已被用户否决）。每条轨迹至多一个 K。
- 只讨论这版 prompt 的问题；更大的方法改动放到最后的 Optional 里，最多 3 条。

## 需要的输出

按严重程度排序的具体问题清单（最多 8 条）。每条给出：问题、它会在哪类轨迹上导致什么错误结果（最好引用上表的
轨迹或 `keyturn/episodes/*.md` 里的具体 turn）、建议替换的 prompt 原文（英文，给出被替换的句子和新句子）。
最后一句话结论：v6 是否可以按现在的样子去跑测试，还是应当先改哪几条。
