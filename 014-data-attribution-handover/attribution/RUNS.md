# 012 数据归因实验的运行索引

由 012 的 256 个 `run.json` 生成（2026-12-17）。**状态列取自各运行的状态文件**，没有状态文件时才取 `run.json` 的 `status` 字段。`run.json` 里有 162 个运行的 `status` 仍写着 `planned`，其中大多数实际已完成，以本表为准。

“文件”列是本目录 `runs/<运行>/` 下随快照带来的文件；其余产物（样本、梯度、日志）在共享存储的原目录里。

状态统计：succeeded 245，cancelled 4，planned 4，running* 3（带 * 的是状态文件停在运行中、但集群上已没有对应作业）。

各条线的运行数：关键 turn 41，思考失控循环 38，跨任务行为定位 37，结果相关行为 28，同前缀重采样 22，索引与数值校准 21，TB-dev-v2 单题归因 20，同前缀重采样（思考标签） 12，高分样本复查 8，SFT 监督分析 8，async 单题归因 7，非法转义 7，基线评测 5，计划 1，目标行为筛选 1。

| 创建日期 | 运行 | 线 | 类型 | 状态 | 文件 | 标题 |
|---|---|---|---|---|---|---|
| 2026-12-02 | `assets` | 索引与数值校准 | analysis | succeeded | — | LoRIF Audit · 固定模型与数据版本 |
| 2026-12-02 | `behavior-scale-b300` | 跨任务行为定位 | analysis | succeeded | result.json、REPORT.md | LoRIF · 解析错误与命令形式 · B300 全轨迹复验 |
| 2026-12-02 | `behavior-scale-comparison` | 跨任务行为定位 | analysis | succeeded | result.json、REPORT.md | LoRIF Audit · 跨任务行为定位 · 留出和范围复核 |
| 2026-12-02 | `behavior-scale-exception-sampling` | 跨任务行为定位 | analysis | succeeded | result.json | LoRIF Audit · 6 个执行异常上下文的同前缀复采 |
| 2026-12-02 | `behavior-scale-format` | 跨任务行为定位 | analysis | succeeded | result.json、REPORT.md | LoRIF Audit · 工具格式纠错 · 12 题 48 条轨迹 |
| 2026-12-02 | `behavior-scale-format-attribution` | 跨任务行为定位 | analysis | succeeded | result.json、REPORT.md | LoRIF Audit · H200 格式恢复、命令风格与梯度稳定性 |
| 2026-12-02 | `behavior-scale-retrieval` | 跨任务行为定位 | analysis | succeeded | result.json | LoRIF · 解析拒绝与命令样式的排名复查 |
| 2026-12-02 | `behavior-scale-sampling` | 跨任务行为定位 | analysis | succeeded | result.json | LoRIF Audit · 同决策点多样本重采样 |
| 2026-12-02 | `behavior-scale-tool` | 跨任务行为定位 | analysis | succeeded | result.json、REPORT.md | LoRIF Audit · 缺失命令后的工具选择 |
| 2026-12-02 | `completion-mechanism-review` | TB-dev-v2 单题归因 | analysis | succeeded | result.json、REPORT.md | LoRIF Audit · 提前结束的间接行为联系与差分分解 |
| 2026-12-02 | `index` | 索引与数值校准 | analysis | cancelled | — | LoRIF Audit · LoRIF 全量 turn 索引 |
| 2026-12-02 | `index-0` | 索引与数值校准 | analysis | cancelled | — | LoRIF Audit · H200 索引分片 index-0 |
| 2026-12-02 | `index-1` | 索引与数值校准 | analysis | cancelled | — | LoRIF Audit · H200 索引分片 index-1 |
| 2026-12-02 | `pilot` | 索引与数值校准 | analysis | succeeded | result.json | LoRIF Audit · H200 投影、分解正确性与速度预检 |
| 2026-12-02 | `plan` | 计划 | analysis | planned | — | LoRIF audit · 设计与验收标准 |
| 2026-12-02 | `prepare` | 索引与数值校准 | analysis | succeeded | result.json | LoRIF Audit · Assistant turn 普查和监督标签 |
| 2026-12-02 | `shared-forward-pilot` | 索引与数值校准 | analysis | succeeded | result.json、REPORT.md | LoRIF Audit · H200 相邻 turns 共享前向对照 |
| 2026-12-02 | `shared-forward-pilot-v2` | 索引与数值校准 | analysis | succeeded | result.json、REPORT.md | LoRIF Audit · H200 共享前向复测与显存核验 |
| 2026-12-02 | `tbv2-async-attribution` | TB-dev-v2 单题归因 | analysis | succeeded | result.json、REPORT.md | LoRIF Audit · TB-dev-v2 async worker queue 关键 turn 归因 |
| 2026-12-02 | `tbv2-async-rejudge` | TB-dev-v2 单题归因 | analysis | succeeded | result.json | LoRIF Audit · async worker queue 干净沙箱复验 |
| 2026-12-02 | `tbv2-async-rollouts` | TB-dev-v2 单题归因 | evaluation | succeeded | result.json | LoRIF Audit · TB-dev-v2 async worker queue 正负轨迹 |
| 2026-12-02 | `tbv2-async-route-counterfactual` | TB-dev-v2 单题归因 | analysis | succeeded | result.json | LoRIF Audit · 同一补丁的路由反事实 |
| 2026-12-02 | `tbv2-async-serve` | TB-dev-v2 单题归因 | analysis | succeeded | result.json | LoRIF Audit · TB-dev-v2 推理服务 |
| 2026-12-02 | `tbv2-completion-attribution` | TB-dev-v2 单题归因 | analysis | succeeded | result.json、REPORT.md | LoRIF Audit · H200 同前缀错误与纠正梯度差 |
| 2026-12-02 | `tbv2-completion-b300-attribution` | TB-dev-v2 单题归因 | analysis | succeeded | result.json、REPORT.md | LoRIF Audit · B300 全量轨迹排名 · 平均与同前缀对比 |
| 2026-12-02 | `tbv2-completion-mean-attribution` | TB-dev-v2 单题归因 | analysis | succeeded | result.json、REPORT.md | LoRIF Audit · H200 跨题错误梯度平均 |
| 2026-12-02 | `tbv2-completion-probe-iris` | TB-dev-v2 单题归因 | analysis | succeeded | result.json | LoRIF Audit · Iris 缺失 CSV 表头后的同状态重采样 |
| 2026-12-02 | `tbv2-completion-probe-pandas` | TB-dev-v2 单题归因 | analysis | succeeded | result.json | LoRIF Audit · pandas-etl 错误城市字段后的同状态重采样 |
| 2026-12-02 | `tbv2-completion-probe-pilot` | TB-dev-v2 单题归因 | analysis | succeeded | result.json | LoRIF Audit · CSV 已知失败上下文回放预检 |
| 2026-12-02 | `tbv2-completion-probes` | TB-dev-v2 单题归因 | analysis | succeeded | result.json | LoRIF Audit · 跨题过早完成 · 同状态分叉采样 |
| 2026-12-02 | `tbv2-completion-rollouts` | TB-dev-v2 单题归因 | evaluation | succeeded | result.json | LoRIF Audit · 跨题过早完成 · 12 题 × 4 轨迹 |
| 2026-12-02 | `tbv2-completion-screen` | TB-dev-v2 单题归因 | analysis | succeeded | result.json | LoRIF Audit · 跨题过早完成 · 跨题行为筛查 |
| 2026-12-02 | `tbv2-completion-serve` | TB-dev-v2 单题归因 | analysis | succeeded | result.json | LoRIF Audit · 跨题过早完成 · ColdStart 8B 推理 |
| 2026-12-02 | `tbv2-turn-attribution` | TB-dev-v2 单题归因 | analysis | succeeded | result.json、REPORT.md | LoRIF Audit · H200 关键 turn 归因 |
| 2026-12-02 | `tbv2-turn-exact-assertions` | TB-dev-v2 单题归因 | analysis | succeeded | result.json | LoRIF Audit · 结束轨迹的原始 verifier 断言 |
| 2026-12-02 | `tbv2-turn-rollouts` | TB-dev-v2 单题归因 | evaluation | cancelled | — | LoRIF Audit · TB-dev-v2 CSV 合并题正负轨迹 |
| 2026-12-02 | `tbv2-turn-serve` | TB-dev-v2 单题归因 | analysis | succeeded | result.json | LoRIF Audit · TB-dev-v2 ColdStart 8B 推理服务 |
| 2026-12-02 | `trajectory-b300-pilot` | 索引与数值校准 | analysis | succeeded | result.json、REPORT.md | LoRIF Audit · 整条轨迹索引 · B300 无 checkpointing 测速 |
| 2026-12-02 | `trajectory-index` | 索引与数值校准 | analysis | succeeded | result.json | LoRIF Audit · B300 全量轨迹索引 |
| 2026-12-02 | `trajectory-index-0` | 索引与数值校准 | analysis | succeeded | result.json | LoRIF Audit · B300 轨迹索引 worker 0 |
| 2026-12-02 | `trajectory-index-1` | 索引与数值校准 | analysis | succeeded | result.json | LoRIF Audit · B300 轨迹索引 worker 1 |
| 2026-12-03 | `async-dispatch-attribution` | async 单题归因 | analysis | succeeded | result.json、REPORT.md | 未等待投递的归因 · H200 单轮训练样本 |
| 2026-12-03 | `async-dispatch-b300` | async 单题归因 | analysis | succeeded | result.json、REPORT.md | 未等待投递的归因 · B300 完整训练轨迹 |
| 2026-12-03 | `async-dispatch-corpus` | async 单题归因 | analysis | succeeded | result.json、REPORT.md | 训练语料中的协程投递 · 独立 AST 标签与实际警告 |
| 2026-12-03 | `async-dispatch-failing-function` | async 单题归因 | analysis | running（过时：作业已不存在） | REPORT.md | 训练 turn 16162 · await 是否真的触发预期异常 |
| 2026-12-03 | `async-dispatch-mechanism` | async 单题归因 | analysis | succeeded | result.json、REPORT.md | 异步任务已登记但未投递 · 六格原题测试 |
| 2026-12-03 | `async-dispatch-training-edit` | async 单题归因 | analysis | succeeded | result.json、REPORT.md | 正确等待的训练操作 · 删除与等义括号干预 |
| 2026-12-03 | `behavior-blank-loop-screen` | 跨任务行为定位 | analysis | succeeded | result.json、REPORT.md | LoRIF · 极端重复字符在监督中的基数 |
| 2026-12-03 | `behavior-grid-stalled-foreground` | 跨任务行为定位 | analysis | succeeded | result.json、REPORT.md | LoRIF · 等待前台计算的真实代价 |
| 2026-12-03 | `behavior-scale-all-draws-attribution` | 跨任务行为定位 | analysis | succeeded | result.json、REPORT.md | LoRIF · 全部可用分支、同题扩大样本数 |
| 2026-12-03 | `behavior-scale-all-draws-retrieval` | 跨任务行为定位 | analysis | succeeded | result.json | LoRIF · 全分支差分的检索复核 |
| 2026-12-03 | `behavior-scale-brace-attribution` | 跨任务行为定位 | analysis | succeeded | result.json | LoRIF · H200 前置花括号最小反事实 |
| 2026-12-03 | `behavior-scale-brace-b300` | 跨任务行为定位 | analysis | succeeded | result.json、REPORT.md | LoRIF · B300 前置花括号受控实验及未见轨迹 |
| 2026-12-03 | `behavior-scale-brace-gold` | 跨任务行为定位 | analysis | succeeded | result.json | LoRIF · 全训练侧花括号 parser 复验 |
| 2026-12-03 | `behavior-scale-brace-retrieval` | 跨任务行为定位 | analysis | succeeded | result.json、REPORT.md | LoRIF · 原训练语料的花括号首对象偏移 |
| 2026-12-03 | `behavior-scale-brace-screen` | 跨任务行为定位 | analysis | succeeded | result.json、REPORT.md | LoRIF · 自然回复中的前置花括号捕获 |
| 2026-12-03 | `behavior-scale-equivalent-attribution` | 跨任务行为定位 | analysis | succeeded | result.json、REPORT.md | LoRIF · 固定 Python 程序，只替换 shell 调用形式 |
| 2026-12-03 | `behavior-scale-equivalent-retrieval` | 跨任务行为定位 | analysis | succeeded | result.json、REPORT.md | LoRIF · 同程序写法对照的检索验证 |
| 2026-12-03 | `behavior-scale-exception-attribution` | 跨任务行为定位 | analysis | succeeded | result.json、REPORT.md | LoRIF Audit · 重复确定性异常与局部纠正的 H200 归因 |
| 2026-12-03 | `behavior-scale-exception-b300` | 跨任务行为定位 | analysis | succeeded | result.json、REPORT.md | LoRIF · B300 全量轨迹 执行异常 复验 |
| 2026-12-03 | `behavior-scale-exception-retrieval` | 跨任务行为定位 | analysis | succeeded | result.json | LoRIF · 工具异常后修正与复发的训练样本复查 |
| 2026-12-03 | `behavior-scale-norm` | 跨任务行为定位 | analysis | succeeded | result.json | LoRIF · 训练梯度范数对检索方向的影响 |
| 2026-12-03 | `behavior-scale-parser-provenance` | 跨任务行为定位 | analysis | succeeded | result.json | LoRIF · 训练目标与历史 parser 反馈核对 |
| 2026-12-03 | `behavior-scale-pip-fixture` | 跨任务行为定位 | analysis | succeeded | result.json | LoRIF Audit · pip 自测能否暴露缺包 |
| 2026-12-03 | `behavior-scale-python-specificity` | 跨任务行为定位 | analysis | succeeded | result.json、REPORT.md | LoRIF · 在 Python 工具调用内部检查写法归因 |
| 2026-12-03 | `behavior-scale-rank17-audit` | 跨任务行为定位 | analysis | succeeded | result.json、REPORT.md | LoRIF · 重复解析错误第 17 名前的全部训练 turn |
| 2026-12-03 | `behavior-scale-semantic-b300` | 跨任务行为定位 | analysis | succeeded | result.json | LoRIF · B300 两组语义与未转义花括号串行复验 |
| 2026-12-03 | `behavior-scale-verification` | 跨任务行为定位 | analysis | succeeded | result.json、REPORT.md | LoRIF Audit · 验证是否能发现错误 · 同前缀自然分叉 |
| 2026-12-03 | `behavior-scale-verification-attribution` | 跨任务行为定位 | analysis | succeeded | result.json、REPORT.md | LoRIF Audit · H200 可证伪验收与代理检查 |
| 2026-12-03 | `behavior-scale-verification-b300` | 跨任务行为定位 | analysis | succeeded | result.json、REPORT.md | LoRIF · B300 全量轨迹 验收是否可证伪 复验 |
| 2026-12-03 | `behavior-wrapper-intervention` | 跨任务行为定位 | analysis | succeeded | result.json、REPORT.md | LoRIF Audit · H200 训练 turn 的命令包装干预 |
| 2026-12-03 | `outcome-audit-round2` | 结果相关行为 | analysis | running（过时：作业已不存在） | — | LoRIF · 影响验收的模型行为与训练样本 · 综合复核 |
| 2026-12-03 | `outcome-conditioned-stop-attribution` | 结果相关行为 | analysis | succeeded | result.json | LoRIF · 验收结果与停止决定 · H200 双差分 |
| 2026-12-03 | `outcome-conditioned-stop-gold` | 结果相关行为 | analysis | succeeded | result.json | LoRIF · 验收结果与停止决定 · 盲审训练机会 |
| 2026-12-03 | `outcome-conditioned-stop-review` | 结果相关行为 | analysis | succeeded | result.json、REPORT.md | LoRIF · 验收结果与停止决定 · 未去重头部与对照 |
| 2026-12-03 | `outcome-expansion-transfer` | 结果相关行为 | analysis | succeeded | result.json、REPORT.md | LoRIF · 文件快照与延迟展开的配对行为测试 |
| 2026-12-03 | `outcome-field-selection-attribution` | 结果相关行为 | analysis | succeeded | result.json、REPORT.md | LoRIF · 提取末字段 · H200 同前缀 query |
| 2026-12-03 | `outcome-field-selection-b300` | 结果相关行为 | analysis | succeeded | result.json、REPORT.md | LoRIF · 提取末字段 · B300 轨迹复核 |
| 2026-12-03 | `outcome-field-selection-retrieval` | 结果相关行为 | analysis | succeeded | result.json、REPORT.md | LoRIF · 提取末字段 · 训练机会、原文与对照 |
| 2026-12-03 | `outcome-file-delivery-feasibility` | 结果相关行为 | analysis | succeeded | result.json、REPORT.md | LoRIF · 按指定路径交付数据产物 · 原题与训练语料可行性 |
| 2026-12-03 | `outcome-quote-attribution` | 结果相关行为 | analysis | succeeded | result.json、REPORT.md | LoRIF · 写入可运行日志脚本 · H200 早展开与保留运行期变量 |
| 2026-12-03 | `outcome-quote-b300` | 结果相关行为 | analysis | succeeded | result.json、REPORT.md | LoRIF · 写入可运行日志脚本 · B300 未见源轨迹独立验证 |
| 2026-12-03 | `outcome-quote-general-write` | 结果相关行为 | analysis | running（过时：作业已不存在） | — | LoRIF · 广义带引号的 heredoc 文件写入 |
| 2026-12-03 | `outcome-quote-gold` | 结果相关行为 | analysis | succeeded | result.json、REPORT.md | LoRIF · 不看分数标注训练中真实 heredoc 写文件机会 |
| 2026-12-03 | `outcome-quote-heldout` | 结果相关行为 | analysis | succeeded | result.json、REPORT.md | LoRIF · 不同原始轨迹的日志脚本复核 |
| 2026-12-03 | `outcome-quote-outcome` | 结果相关行为 | analysis | succeeded | result.json、REPORT.md | LoRIF · 模型日志脚本的限定符对原题得分的影响 |
| 2026-12-03 | `outcome-quote-retrieval` | 结果相关行为 | analysis | succeeded | result.json、REPORT.md | LoRIF · 写入可运行日志脚本 · 敏感脚本、同形无变量与未引用对照 |
| 2026-12-03 | `outcome-quote-support-attribution` | 结果相关行为 | analysis | succeeded | result.json | LoRIF · 同样带引号时对比展开项 · attribution |
| 2026-12-03 | `outcome-quote-support-b300` | 结果相关行为 | analysis | succeeded | result.json | LoRIF · 同样带引号时对比展开项 · b300 |
| 2026-12-03 | `outcome-quote-support-retrieval` | 结果相关行为 | analysis | planned | — | LoRIF · 同样带引号时对比展开项 · retrieval |
| 2026-12-03 | `top-readback` | 高分样本复查 | analysis | succeeded | result.json、REPORT.md | 全库前三名为何得高分 · 逐回复分解与原文干预 |
| 2026-12-03 | `top-readback-edits` | 高分样本复查 | analysis | succeeded | result.json、REPORT.md | LoRIF · 解析错误查询原始前三名的训练文字干预 |
| 2026-12-03 | `top-readback-sides` | 高分样本复查 | analysis | succeeded | result.json、REPORT.md | LoRIF · 全库原始前三训练 turn 的正负回复分解 |
| 2026-12-04 | `audit-async-state-crossover` | async 单题归因 | analysis | succeeded | result.json、REPORT.md | LoRIF · 同一任务：看到入队故障还是 HTTP 路由故障后，选哪项修复 |
| 2026-12-04 | `behavior-native-parser-attribution` | 跨任务行为定位 | analysis | succeeded | result.json、REPORT.md | LoRIF · 原始生成 token · 全训练库归因与轨迹审核 |
| 2026-12-04 | `behavior-native-parser-sampling` | 跨任务行为定位 | analysis | succeeded | result.json | LoRIF · 原始生成 token · 同一前缀重采样与 Harbor 判定 |
| 2026-12-04 | `external-observation-confirm` | 结果相关行为 | analysis | succeeded | result.json、REPORT.md | 训练外真实终端观察 · 010 原消息与 002 TBLite 外部补充 |
| 2026-12-04 | `external-observation-pairs` | 结果相关行为 | analysis | succeeded | result.json、REPORT.md | 实际外部 TB 轨迹 · 相同命令后环境观察与真实下一步 |
| 2026-12-04 | `lorif-b300-exact-calibration` | 索引与数值校准 | analysis | succeeded | result.json、REPORT.md | LoRIF · B300 9437 条整轨迹的曲率近似与同阻尼精确解 |
| 2026-12-04 | `lorif-b300-trajectory-rank` | 索引与数值校准 | analysis | succeeded | result.json、REPORT.md、comparison.json | B300 完整轨迹 · 存储秩对真实梯度的误差 |
| 2026-12-04 | `lorif-exact-heads` | 索引与数值校准 | analysis | succeeded | result.json、REPORT.md | LoRIF · 同阻尼精确曲率前五名、分解与开销 |
| 2026-12-04 | `lorif-projection-all-blocks` | 索引与数值校准 | analysis | succeeded | result.json、REPORT.md、summary.json、comparison.json | 全部252个模块的随机投影校准 |
| 2026-12-04 | `lorif-projection-rank-joint` | 索引与数值校准 | analysis | succeeded | result.json、REPORT.md、comparison.json | LoRIF · 库外独立来源上的投影宽度 × 训练因子秩 |
| 2026-12-04 | `lorif-projection-reference` | 索引与数值校准 | analysis | succeeded | result.json、REPORT.md、summary.json、comparison.json | LoRIF · 投影维度对精确梯度 |
| 2026-12-04 | `lorif-rank-calibration` | 索引与数值校准 | analysis | succeeded | result.json、REPORT.md | LoRIF · 全库谱秩与训练梯度压缩秩的独立数值校准 |
| 2026-12-04 | `lorif-reasoning-audit` | 索引与数值校准 | analysis | succeeded | result.json、REPORT.md | LoRIF · 前三名解释、数值校准与思考 |
| 2026-12-04 | `native-parser-top-mechanism` | 跨任务行为定位 | analysis | succeeded | result.json、REPORT.md | LoRIF · 全库前三训练 turn 的推理和动作贡献 |
| 2026-12-04 | `next-action-deliberation` | SFT 监督分析 | analysis | succeeded | result.json、REPORT.md、summary.json | 同五题 · 允许先推理后选择的末尾决定 |
| 2026-12-04 | `next-action-outcome-crossover` | SFT 监督分析 | evaluation | succeeded | result.json、REPORT.md | OpenThinkerAgent 与 Qwen3 基座 · 同一任务换故障，下一步行动是否随之改变 |
| 2026-12-04 | `next-action-thought-swap` | SFT 监督分析 | analysis | planned | — | 五个实测故障 · 把模型自行写出的思考换给另一个状态 |
| 2026-12-04 | `outcome-pip-state-attribution` | 结果相关行为 | analysis | succeeded | result.json、REPORT.md | LoRIF Audit · 安装记录与包文件冲突 · H200 全库归因 |
| 2026-12-04 | `outcome-pip-state-verifier` | 结果相关行为 | validation | succeeded | result.json、REPORT.md | LoRIF Audit · 安装记录与实际 Python 模块矛盾 · 原题复验 |
| 2026-12-04 | `scope-repair-native-attribution` | 结果相关行为 | analysis | succeeded | result.json、REPORT.md | 原始思考与输入覆盖故障的全库 LoRIF 归因 |
| 2026-12-04 | `scope-repair-native-sampling` | 结果相关行为 | sampling | succeeded | result.json | 有真实验收的输入覆盖故障 · 收集模型下一步 |
| 2026-12-04 | `scope-repair-native-sampling-extra` | 结果相关行为 | analysis | succeeded | result.json | 输入覆盖故障 · 日志严重度场景的独立补采 |
| 2026-12-04 | `sft-environment-to-action` | SFT 监督分析 | analysis | succeeded | result.json、REPORT.md、comparison.json | LoRIF · SFT 前后环境观察与下一步行动 |
| 2026-12-04 | `sft-gradient-target-balance` | SFT 监督分析 | analysis | succeeded | result.json、REPORT.md、summary.json | 真实 SFT 数据 · 32 个分数盲选 turn 的监督梯度分解 |
| 2026-12-04 | `sft-neutral-action-choice` | SFT 监督分析 | analysis | succeeded | result.json、REPORT.md、comparison.json | SFT 前后 · 无理由提示的观测与两个真实命令交叉 |
| 2026-12-04 | `sft-observation-confirmation` | SFT 监督分析 | analysis | succeeded | result.json、REPORT.md、comparison.json | SFT 前后真实状态依赖 · 其余所有可比来源与代码正文 |
| 2026-12-04 | `sft-thought-supervision` | SFT 监督分析 | analysis | succeeded | result.json、REPORT.md | LoRIF · 训练思考与行动的监督 |
| 2026-12-04 | `thinking-tag-direct-model` | 同前缀重采样（思考标签） | analysis | succeeded | result.json、REPORT.md | LoRIF · 用 Transformers 直接生成复验重复思考标签 |
| 2026-12-04 | `thinking-tag-provenance` | 同前缀重采样（思考标签） | analysis | succeeded | result.json、REPORT.md | LoRIF · 思考标签来自生成还是训练格式 |
| 2026-12-04 | `top-readback-all-first2` | 高分样本复查 | analysis | succeeded | result.json、REPORT.md | LoRIF · 原 71 个回复的最初两 token 对全库排名的贡献 |
| 2026-12-04 | `top-readback-query-boundary` | 高分样本复查 | analysis | succeeded | result.json、REPORT.md | LoRIF · 原始前三 · 推理文字与闭合标签分开改写 |
| 2026-12-04 | `top-readback-query-check` | 高分样本复查 | analysis | succeeded | result.json、REPORT.md | LoRIF · 全库前三 · 固定队列动作的 query 端文字干预 |
| 2026-12-04 | `top-readback-query-whitespace` | 高分样本复查 | analysis | succeeded | result.json、REPORT.md | LoRIF · 同一 s06 回复的三处换行及各 token 损失 |
| 2026-12-04 | `top-readback-rest-training` | 高分样本复查 | analysis | succeeded | result.json、REPORT.md | LoRIF · 去掉 query 首两 token 后的真实前三训练文本 |
| 2026-12-05 | `outcome-pip-state-micro-sft` | 结果相关行为 | analysis | succeeded | result.json、REPORT.md | LoRIF · 原始召回样本的小步 SFT 与独立上下文检验 |
| 2026-12-05 | `outcome-schedule-date-verifier` | 结果相关行为 | validation | succeeded | result.json、REPORT.md | LoRIF · 假期排期日期提取 · 原题配对复验 |
| 2026-12-05 | `same-prefix-audit-20261205` | 同前缀重采样 | analysis | succeeded | result.json、REPORT.md | LoRIF · 固定失败前缀重采样 · 12 月 5 日 |
| 2026-12-05 | `same-prefix-newline-inspection` | 同前缀重采样 | analysis | succeeded | result.json、REPORT.md | LoRIF · 单双换行的三对真实原始回复审阅 |
| 2026-12-05 | `same-prefix-pip-action-h200` | 同前缀重采样 | analysis | succeeded | result.json、REPORT.md | LoRIF · Python · 真实首个有效动作的 token 区间 · H200 |
| 2026-12-05 | `same-prefix-pip-action-panel` | 同前缀重采样 | analysis | succeeded | result.json | LoRIF · 同一 Python 前缀 · 原始动作 token 对照 |
| 2026-12-05 | `same-prefix-pip-alternative-panel` | 同前缀重采样 | analysis | succeeded | result.json | LoRIF · 同前缀重试 Python 安装 · 明确替代动作对照 |
| 2026-12-05 | `same-prefix-pip-broad-h200` | 同前缀重采样 | analysis | succeeded | result.json、REPORT.md | LoRIF · Python · 确定不重试的其他动作 · H200 |
| 2026-12-05 | `same-prefix-pip-heldout` | 同前缀重采样 | sampling | succeeded | result.json、REPORT.md | LoRIF · Python 两条独立失败历史的原始重采样 |
| 2026-12-05 | `same-prefix-pip-sampling` | 同前缀重采样 | sampling | succeeded | result.json、REPORT.md | LoRIF · 同一失败前缀重复采样 · Python 安装状态 |
| 2026-12-05 | `same-prefix-pip-sampling-extra` | 同前缀重采样 | sampling | succeeded | result.json、REPORT.md | LoRIF · 同一 Python 失败前缀 · 两批独立增量采样 |
| 2026-12-05 | `same-prefix-pip-wrapper-h200` | 同前缀重采样 | analysis | succeeded | result.json、REPORT.md | LoRIF · Python 相同原始回复 · 命令启动与参数分解 |
| 2026-12-05 | `same-prefix-think-newline-harbor` | 同前缀重采样 | analysis | succeeded | result.json、REPORT.md | LoRIF · 换行干预后的原版 Harbor 解析 |
| 2026-12-05 | `same-prefix-think-newline-intervention` | 同前缀重采样 | analysis | succeeded | result.json、REPORT.md | LoRIF · 只固定第二个生成 token 的重复思考检验 |
| 2026-12-05 | `same-prefix-think-newline-token-h200` | 同前缀重采样 | analysis | succeeded | result.json、REPORT.md | LoRIF · 只给第一个开标签后的换行 token 算分 |
| 2026-12-05 | `same-prefix-think-parser-effect` | 同前缀重采样 | analysis | succeeded | result.json、REPORT.md | LoRIF · 重复思考标签对 Harbor 解析的单处改动验证 |
| 2026-12-05 | `schedule-same-prefix-action-h200` | 同前缀重采样 | analysis | succeeded | result.json、REPORT.md | LoRIF · 仅对实际日期结束表达式计算同前缀梯度 · H200 |
| 2026-12-05 | `schedule-same-prefix-b300` | 同前缀重采样 | analysis | succeeded | result.json、REPORT.md | LoRIF · 误读日程括号备注的同前缀自然回复 · B300 |
| 2026-12-05 | `schedule-same-prefix-h200` | 同前缀重采样 | analysis | succeeded | result.json、REPORT.md | LoRIF · 误读日程括号备注的同前缀自然回复 · H200 |
| 2026-12-05 | `schedule-same-prefix-local-training-parts` | 同前缀重采样 | analysis | succeeded | result.json、REPORT.md | LoRIF · 日期结束表达式归因的全库原始前三分解 |
| 2026-12-05 | `schedule-same-prefix-replicate-action-h200` | 同前缀重采样 | analysis | planned | — | LoRIF · 仅对实际日期结束表达式计算同前缀梯度 · H200 |
| 2026-12-05 | `schedule-same-prefix-replicate-h200` | 同前缀重采样 | analysis | succeeded | result.json、REPORT.md | LoRIF · 同一日程日期错误 s03 独立种子复采 · H200 |
| 2026-12-05 | `schedule-same-prefix-sampling` | 同前缀重采样 | analysis | succeeded | result.json、REPORT.md | LoRIF · 日期注释当作日期 · 固定历史前缀重采样 |
| 2026-12-05 | `schedule-same-prefix-sampling-replicate` | 同前缀重采样 | analysis | succeeded | result.json、REPORT.md | LoRIF · 日期注释放进日期字段 · 同一 s03 前缀独立复采 |
| 2026-12-05 | `think-repeat-common-opening-control` | 同前缀重采样（思考标签） | analysis | succeeded | result.json、REPORT.md | LoRIF · 重复 think 归因 · 固定相同开头与长度配对 |
| 2026-12-05 | `think-repeat-controlled-b300` | 同前缀重采样（思考标签） | analysis | succeeded | result.json、REPORT.md | LoRIF · 重复 think 的开头与长度控制 · B300 全轨迹库 |
| 2026-12-05 | `think-repeat-heldout-attribution` | 同前缀重采样（思考标签） | analysis | succeeded | result.json、REPORT.md | LoRIF · 重复 think 的后续标签归因 · 独立种子复验 |
| 2026-12-05 | `think-repeat-heldout-sampling` | 同前缀重采样（思考标签） | analysis | succeeded | result.json、REPORT.md | LoRIF · 重复思考标签 · 两个独立种子面板复验 |
| 2026-12-05 | `think-repeat-same-prefix-attribution` | 同前缀重采样（思考标签） | analysis | succeeded | result.json、REPORT.md | LoRIF · 同一失败前缀重复 think 的全库归因 |
| 2026-12-05 | `think-repeat-same-prefix-sampling` | 同前缀重采样（思考标签） | analysis | succeeded | result.json、REPORT.md | LoRIF · 同一失败前缀重采样重复 <think> |
| 2026-12-05 | `think-repeat-top-training-regions` | 同前缀重采样（思考标签） | analysis | succeeded | result.json、REPORT.md | LoRIF · 重复 think 后续标签的真实训练 turn 分段 |
| 2026-12-05 | `think-repeat-training-rank-sweep` | 同前缀重采样（思考标签） | analysis | succeeded | result.json、REPORT.md | LoRIF · 固定索引曲率下真实训练样本的秩扫描 |
| 2026-12-05 | `think-training-parser-readback` | 同前缀重采样（思考标签） | analysis | succeeded | result.json、REPORT.md | LoRIF · 召回训练目标的原版解析器离线检查 |
| 2026-12-05 | `think-training-prior-parser-error` | 同前缀重采样（思考标签） | analysis | succeeded | result.json、REPORT.md | LoRIF · 召回训练 turn 的上一条解析失败溯源 |
| 2026-12-06 | `contrast-smoke` | 思考失控循环 | validation | succeeded | — | LoRIF · contrast_attr 管线冒烟测试 · B300 全轨迹库 · 2 条样本 |
| 2026-12-06 | `eval-coldstart-chatml` | 基线评测 | evaluation | succeeded | result.json | ColdStart-8B · TB-dev 70×4 · Terminus-2 · chatml harness · 基线评测 |
| 2026-12-06 | `eval-coldstart-qwen3parser` | 基线评测 | evaluation | succeeded | result.json | ColdStart-8B · TB-dev 70×4 · Terminus-2 · qwen3parser harness · 基线评测 |
| 2026-12-06 | `eval-serve-chatml` | 基线评测 | validation | succeeded | — | ColdStart-8B 推理服务 · chatml harness · 1×H200 |
| 2026-12-06 | `eval-serve-qwen3parser` | 基线评测 | validation | succeeded | — | ColdStart-8B 推理服务 · qwen3parser harness · 1×H200 |
| 2026-12-06 | `loop-attr` | 思考失控循环 | analysis | succeeded | — | LoRIF · 思考失控循环 · 同前缀对比归因 · B300 全轨迹索引 (9,437 trajectories) |
| 2026-12-06 | `loop-attr-32k` | 思考失控循环 | analysis | succeeded | — | LoRIF · 思考失控循环 · 同前缀对比归因 · 32K 截断修补索引（9,437 条轨迹，按原训练实际覆盖的 token） |
| 2026-12-06 | `loop-attr-gate` | 思考失控循环 | analysis | succeeded | summary.json | LoRIF · 思考失控循环 · 因果检验前的检索门槛：保留 token 标签 + qnorm + H200 对齐修正 |
| 2026-12-06 | `loop-attr-h200` | 思考失控循环 | analysis | succeeded | — | LoRIF · 思考失控循环 · 同前缀对比归因 · H200 assistant-turn 索引 (19,968 turns) |
| 2026-12-06 | `loop-attr-qnorm` | 思考失控循环 | analysis | succeeded | summary.json | LoRIF · 思考失控循环 · 同前缀对比归因 · 查询样本单位范数归一化（修正 loop/非 loop 梯度尺度失衡） |
| 2026-12-06 | `loop-attr-reliable` | 思考失控循环 | analysis | succeeded | — | LoRIF · 思考失控循环 · 同前缀对比归因 · 仅可靠行索引（原训练完整覆盖的 7,558 条轨迹） |
| 2026-12-06 | `loop-attr-reliable-relatif` | 思考失控循环 | analysis | succeeded | — | LoRIF · 思考失控循环 · 同前缀对比归因 · 可靠行索引（7,558 条）· RelatIF 归一化 |
| 2026-12-06 | `loop-resample` | 思考失控循环 | sampling | succeeded | — | LoRIF · 思考失控循环 · 同前缀重采样 · 14 前缀×48 · chatml |
| 2026-12-06 | `loop-sft` | 思考失控循环 | training | succeeded | result.json | LoRIF · 思考失控循环 · 因果检验：按归因选 128 条轨迹继续 SFT（5 组） |
| 2026-12-06 | `loop-sft-eval` | 思考失控循环 | evaluation | succeeded | result.json | LoRIF · 思考失控循环 · 因果检验评测：各 SFT 组在留出循环前缀上的失控率 |
| 2026-12-06 | `loop-sft-qnorm` | 思考失控循环 | training | succeeded | result.json | LoRIF · 思考失控循环 · 因果检验 2：qnorm 归因 top-128 vs 推理量匹配对照，继续 SFT（5 组） |
| 2026-12-06 | `loop-sft-qnorm-eval` | 思考失控循环 | evaluation | succeeded | result.json | LoRIF · 思考失控循环 · 因果检验 2 评测：qnorm top vs 匹配对照在留出循环前缀上的失控率 |
| 2026-12-06 | `loop-topq-inspect` | 思考失控循环 | analysis | succeeded | summary.json | LoRIF · 思考失控循环 · qnorm 召回 top-128 与推理量匹配对照的文本特征对比（近似重复、复述句式） |
| 2026-12-06 | `loop-train-labels` | 思考失控循环 | analysis | succeeded | summary.json | LoRIF · SFT 教师思考中的重复循环 · 训练侧检测标签 |
| 2026-12-06 | `loop-train-labels-32k` | 思考失控循环 | analysis | succeeded | summary.json | LoRIF · SFT 教师思考循环标签 · 仅按原训练 32K 截断后保留的文本重算 |
| 2026-12-06 | `trajectory-index-32k` | 索引与数值校准 | analysis | succeeded | — | LoRIF · B300 轨迹索引按原训练 32K 截断修补（LLaMA-Factory 规则） |
| 2026-12-07 | `behavior-decisions` | 跨任务行为定位 | analysis | succeeded | summary.json | LoRIF · 新目标行为筛选：同类观察后的两种下一步（缺模块是否安装、完成确认、解析错误是否重犯）· 评测与训练决策点 |
| 2026-12-07 | `behavior-mine` | 跨任务行为定位 | analysis | succeeded | summary.json | LoRIF · 新目标行为筛选：TB-dev 模型命令习惯与训练支撑行数（窄支撑候选） |
| 2026-12-07 | `escape-attr` | 非法转义 | analysis | succeeded | — | LoRIF · 非法 JSON 转义 · 最小对查询（模型原回复 vs 只补反斜杠）全库归因 · B300 32K 索引 |
| 2026-12-07 | `escape-attr-32k` | 非法转义 | analysis | succeeded | — | LoRIF · 非法 JSON 转义 · 最小对查询在 32K 截断修补索引上的检索检验（预设门槛） |
| 2026-12-07 | `escape-mine` | 非法转义 | analysis | succeeded | summary.json | LoRIF · 新目标行为：动作 JSON 中的非法反斜杠转义 · 每个反斜杠机会的错误率（评测 vs SFT 目标）与训练金标行 |
| 2026-12-07 | `escape-row-dense` | 非法转义 | analysis | succeeded | — | LoRIF · 非法 JSON 转义 · 整行稠密梯度 vs 存储秩（rank 4/16/32）：信号丢在 token 均值还是 rank-4 压缩（B300，636 行面板） |
| 2026-12-07 | `escape-span-attr` | 非法转义 | analysis | succeeded | — | LoRIF · 非法 JSON 转义 · span 级稀释检验：同一查询对训练 turn 内反斜杠位置的梯度打分（B300，2 worker） |
| 2026-12-07 | `escape-train-labels-32k` | 非法转义 | analysis | succeeded | summary.json | LoRIF · 非法 JSON 转义 · 训练侧金标：按原训练 32K 截断后实际监督的文本逐行扫描 |
| 2026-12-07 | `escape-turn-panel` | 非法转义 | analysis | succeeded | — | LoRIF · 非法 JSON 转义 · turn 级检索：176 个含非法转义的 turn 对全库 2,000 个随机 turn（稠密 / rank 4 / rank 16，B300） |
| 2026-12-07 | `hazard-tokens` | 思考失控循环 | analysis | succeeded | result.json | LoRIF · 思考失控循环 · 关闭风险分数的逐 token 分解：hz_top / hz_bot 共 256 行（B300，fp32 有限差分） |
| 2026-12-07 | `hazard-why` | 思考失控循环 | analysis | succeeded | result.json、summary.json | LoRIF · 思考失控循环 · 关闭风险查询为何把这些行排在前面：训练目标里的“句号→</think>”结构（CPU 描述性分析） |
| 2026-12-07 | `loop-hazard` | 思考失控循环 | analysis | succeeded | result.json | LoRIF · 思考失控循环 · 重设查询目标：逐位置收尾概率（积分关闭风险）是否随循环率变化（11 个已有模型 + 6 个一步模型） |
| 2026-12-07 | `loop-hazard-attr` | 思考失控循环 | analysis | succeeded | result.json | LoRIF · 思考失控循环 · 关闭风险查询梯度：219 个查询样本的 -log Σ p(</think>)（句号后，前 4,096 token） |
| 2026-12-07 | `loop-hazard-attr-32k` | 思考失控循环 | analysis | succeeded | result.json | LoRIF · 思考失控循环 · 关闭风险查询 × 32K 索引：逐行分数、检索与一步臂预测检验 |
| 2026-12-07 | `loop-hzstep` | 思考失控循环 | training | succeeded | result.json | LoRIF · 思考失控循环 · 关闭风险排序的一步因果检验：hz_top / hz_ctrl（匹配）/ hz_bot × 1 步 AdamW（H200×2） |
| 2026-12-07 | `loop-hzstep-eval` | 思考失控循环 | evaluation | succeeded | result.json | LoRIF · 思考失控循环 · 关闭风险排序一步因果检验：留出循环率（21 上下文 × 24 样本，B300 vLLM） |
| 2026-12-07 | `loop-logprob` | 思考失控循环 | analysis | succeeded | result.json | LoRIF · 思考失控循环 · 固定续写的 teacher-forced 对数概率：查询量 Q 与收尾倾向 B 是否随循环率变化（11 个已有模型 + 6 个一步模型） |
| 2026-12-07 | `loop-onestep` | 思考失控循环 | training | succeeded | result.json | LoRIF · 思考失控循环 · 一步检验：128 行全批次只训 1 步（top / 复制 / 2 组匹配对照 / 随机 / bottom，6 组） |
| 2026-12-07 | `loop-onestep-eval` | 思考失控循环 | evaluation | succeeded | result.json | LoRIF · 思考失控循环 · 一步检验评测：6 个一步模型在 21 个留出上下文 × 24 次采样上的循环率（同种子） |
| 2026-12-07 | `loop-onestep2` | 思考失控循环 | training | succeeded | result.json | LoRIF · 思考失控循环 · 一步检验 II：再加 2 组匹配对照 + 排名剂量（band2 及其匹配对照），128 行全批次只训 1 步 |
| 2026-12-07 | `loop-onestep2-eval` | 思考失控循环 | evaluation | succeeded | result.json | LoRIF · 思考失控循环 · 一步检验 II 评测：4 个新一步模型在 21 个留出上下文 × 24 次采样上的循环率（B300，同种子） |
| 2026-12-07 | `loop-sf-query` | 思考失控循环 | analysis | succeeded | result.json | LoRIF · 思考失控循环 · 在策略查询：循环率的 score-function 梯度（序列总 log-prob 对比，复用 32K 索引逐样本分数）— 检索与既有 15 臂回溯检验 |
| 2026-12-07 | `target-screen` | 目标行为筛选 | analysis | succeeded | summary.json | LoRIF · 第二轮目标行为筛选：TB-dev 评测中哪些行为承担性能损失（token 上限、重复动作、卡住命令、题内成败差异） |
| 2026-12-08 | `keyturn-arms` | 关键 turn | training | succeeded | — | LoRIF · 关键 turn 提示查询（mlflow，Query_H）· 一步 AdamW 因果检验：top/bot/随机 128 行（探索性，H200×2） |
| 2026-12-08 | `keyturn-arms-eval` | 关键 turn | evaluation | succeeded | result.json | LoRIF · 关键 turn 提示查询一步臂评测：mlflow 关键 turn 原始提示重采样 96 次（+flood/datacenter 特异性），基座/top/bot/随机（探索性） |
| 2026-12-08 | `keyturn-bon` | 关键 turn | evaluation | succeeded | result.json | LoRIF · 关键 turn Best-of-N · 候选放回环境续跑（分层：judge/正则判对的全跑 ×2，其余每层抽样）· 4 题 · chatml harness |
| 2026-12-08 | `keyturn-bon-smoke` | 关键 turn | evaluation | succeeded | result.json | LoRIF · 关键 turn Best-of-N · 冒烟测试：回放原轨迹复现观察与 reward（4 题）+ 每题 1 个正则判对的候选放回环境续跑（共 8 条，chatml harness） |
| 2026-12-08 | `keyturn-hint` | 关键 turn | analysis | succeeded | result.json | LoRIF · Claude 定位关键 turn · 提示引出的正例（探索性，修订 2）：关键 turn 加一句提示重采样，正例在原始无提示上下文下求梯度（5 上下文 × 192，A100 采样 + B300 梯度） |
| 2026-12-08 | `keyturn-judge` | 关键 turn | analysis | succeeded | result.json | LoRIF · 关键 turn · Agent 判分（rubric v3：动作项 + thinking 项，前缀可判性约束）· Haiku 子 agent 给 4 个上下文 × 192 个候选判分 + 12/上下文 重判 |
| 2026-12-08 | `keyturn-probe` | 关键 turn | analysis | succeeded | result.json | LoRIF · Claude 定位关键 turn · 单条轨迹 + 终局 reward → 关键 turn 重采样 + 判分规则 → 对比查询归因（TB-dev 4 题 5 上下文 × 192，B300） |
| 2026-12-08 | `loop-critic` | 思考失控循环 | analysis | succeeded | result.json | LoRIF · 思考失控循环 · 通用路径查询可行性：冻结模型隐状态上的价值头能否提前预测轮级结果（1,224 条轨迹） |
| 2026-12-08 | `loop-mcadv` | 思考失控循环 | analysis | succeeded | — | LoRIF · 思考失控循环 · 通用轮级探针：蒙特卡洛优势加权的分段策略梯度（176 条轨迹 × ≤3 检查点 × 8 次续写） |
| 2026-12-08 | `loop-mcadv-32k` | 思考失控循环 | analysis | succeeded | result.json | LoRIF · 思考失控循环 · 蒙特卡洛优势轮级探针 × 32K 索引：一步臂预测检验（12 个 Adam 臂） |
| 2026-12-08 | `loop-reinforce` | 思考失控循环 | analysis | succeeded | — | LoRIF · 思考失控循环 · 通用轮级探针扩样：首段 REINFORCE（1,224 条已有生成，33 个上下文） |
| 2026-12-08 | `loop-reinforce-32k` | 思考失控循环 | analysis | succeeded | result.json | LoRIF · 思考失控循环 · 首段 REINFORCE 探针 × 32K 索引：行级可靠性与一步臂预测 |
| 2026-12-08 | `loop-sf-local` | 思考失控循环 | analysis | succeeded | result.json | LoRIF · 思考失控循环 · 通用 turn 级查询（序列总 log-prob 的 score-function 对比）在 12 组一步因果臂上的检验（CPU） |
| 2026-12-08 | `rope-precision` | 思考失控循环 | analysis | succeeded | — | LoRIF · 思考失控循环 · RoPE 频率精度：训练时 bf16（LF/DeepSpeed）vs 推理时 fp32，基座模型 H4 循环风险读数（B300） |
| 2026-12-08 | `sgd-adam-step` | 思考失控循环 | analysis | succeeded | result.json | LoRIF · 思考失控循环 · 一步 SGD vs 一步 Adam（同一批梯度）：9 组 × 精确/bf16 权重，H4 关闭风险读数（B300） |
| 2026-12-08 | `sgd-adam-step-eval` | 思考失控循环 | evaluation | succeeded | result.json | LoRIF · 思考失控循环 · 一步 SGD（bf16 舍入，eta*）9 组留出循环率 vs 一步 Adam（B300） |
| 2026-12-09 | `keyturn-bon-analysis` | 关键 turn | analysis | succeeded | result.json | LoRIF · 关键 turn Best-of-N 分析 · Haiku judge 分 vs 正则 v2 vs 随机挑选的续跑 pass rate（4 题，分层估计 + bootstrap CI） |
| 2026-12-09 | `keyturn-grpo-a` | 关键 turn | training | succeeded | — | LoRIF · 关键 turn 单步 GRPO 可行性 A 组：奖励=真实续跑结局 · LoRA r64 · 离线（keyturn-val 432 个候选）· H200×1 |
| 2026-12-09 | `keyturn-grpo-b` | 关键 turn | training | succeeded | — | LoRIF · 关键 turn 单步 GRPO 可行性 B 组：奖励=定位会话 direct 打分（无需续跑）· LoRA r64 · 离线（与 A 组同一批候选，14 个 context）· A100×1 |
| 2026-12-09 | `keyturn-grpo-eval` | 关键 turn | analysis | succeeded | result.json | LoRIF · 关键 turn 单步 GRPO 可行性评测：基座 vs A 组（真实结局奖励）vs B 组（direct 打分奖励）· 训练前缀 15×16 + 留出前缀 4×24 · 关键 turn 重采 → 真实环境续跑 |
| 2026-12-09 | `keyturn-grpo-eval-a` | 关键 turn | evaluation | succeeded | — | LoRIF · 关键 turn GRPO 评测分组 · A 组（真实结局奖励）· 训练前缀 15×16 + 留出前缀 4×24 · 重采 + 环境续跑 |
| 2026-12-09 | `keyturn-grpo-eval-b` | 关键 turn | evaluation | succeeded | — | LoRIF · 关键 turn GRPO 评测分组 · B 组（direct 打分奖励）· 训练前缀 15×16 + 留出前缀 4×24 · 重采 + 环境续跑 |
| 2026-12-09 | `keyturn-grpo-eval-base-heldout` | 关键 turn | evaluation | succeeded | — | LoRIF · 关键 turn GRPO 评测分组 · 基座 · 留出前缀 4×24 · 重采 + 环境续跑 |
| 2026-12-09 | `keyturn-grpo-eval-base-train` | 关键 turn | evaluation | succeeded | — | LoRIF · 关键 turn GRPO 评测分组 · 基座 · 训练前缀 15×16（与 A/B 同 seed、同 B300） · 重采 + 环境续跑 |
| 2026-12-09 | `keyturn-prompts` | 关键 turn | analysis | succeeded | result.json | LoRIF · 关键 turn · prompt 对照实验：定位 prompt v1 / rubric prompt v1 / 判分 prompt v2 × 模型（Haiku/Sonnet/Opus 5.5、GPT-6.2 Astra 代替 Fable） |
| 2026-12-09 | `keyturn-reward-2a` | 关键 turn | analysis | succeeded | result.json | LoRIF · 关键 turn 奖励方案离线比较（第二阶段 2A）：定位会话直接打分 vs 新会话（完整轨迹 / 仅前缀）· 组内 Pearson · 现有 75 组回复（base / GRPO-A / GRPO-B） |
| 2026-12-09 | `keyturn-v3-bon` | 关键 turn | evaluation | succeeded | result.json | LoRIF · 关键 turn · 定位 v3 改变关键 call 的 context：新关键 turn 重采 24 → 真实环境续跑（条件执行） |
| 2026-12-09 | `keyturn-v3-eval` | 关键 turn | analysis | succeeded | result.json | LoRIF · 关键 turn · 新版 prompt 离线评估：定位 v3（4 模型，会话保留）→ 同会话 rubric-v2 / 直接打分（2 种顺序）→ judge-v3（Haiku）· 消融（v1 rubric 只留决定性项）· 刷分检查 · 18 个 context |
| 2026-12-09 | `keyturn-val` | 关键 turn | analysis | succeeded | result.json | LoRIF · 关键 turn · 扩充验证集：18 个 sometimes-solved 任务 · agent 定位（4 模型多数票）→ 关键 turn 重采 24 → rubric（4 模型）→ Haiku 判分 · 定位 prompt v1 vs v2 |
| 2026-12-09 | `keyturn-val-bon` | 关键 turn | evaluation | succeeded | result.json | LoRIF · 关键 turn · 扩充验证集环境续跑：18 上下文 × 24 候选，各续跑 1 次（ReplayTerminus2 + ColdStart-8B + 原 verifier） |
| 2026-12-10 | `keyturn-d0-prompt-iter` | 关键 turn | analysis | succeeded | result.json | LoRIF · 关键 turn 直接打分（d0）prompt 迭代 · 第 1 轮 v2/v3/v4 加规则 + 第 2 轮 v5/v6/v8 减规则 · 2A 现有 49 组 · dev 8 / test 7 context · Sonnet 会话 fork |
| 2026-12-10 | `keyturn-grpo-b-center` | 关键 turn | training | succeeded | — | LoRIF · 关键 turn 单步 GRPO B-center：与 B 完全相同，只把优势改为“减组均值 ÷ 全体合并标准差”（不按组标准差放大）· LoRA r64 · H200×1 |
| 2026-12-10 | `keyturn-scratch-eval` | 关键 turn | analysis | succeeded | result.json | LoRIF · 关键 turn GRPO 从头评测汇总：基座 vs A vs B vs traj vs B-center（+ A/B/B-center 第 1 个 epoch）· TB-dev 训练任务 15 + 留出任务 9 · 各 16 次 |
| 2026-12-10 | `keyturn-scratch-eval-a` | 关键 turn | evaluation | succeeded | result.json | LoRIF · 关键 turn GRPO 从头评测 · A 组（真实结局奖励 GRPO） · TB-dev 训练任务 15 + 留出任务 9 · 各 16 次 · Terminus-2 chatml |
| 2026-12-10 | `keyturn-scratch-eval-a-ep1` | 关键 turn | evaluation | succeeded | result.json | LoRIF · 关键 turn GRPO A 第 1 个 epoch（11/33 步）从头评测 · 留出任务 9 × 16 · Terminus-2 chatml · 检验优化过度 |
| 2026-12-10 | `keyturn-scratch-eval-b` | 关键 turn | evaluation | succeeded | result.json | LoRIF · 关键 turn GRPO 从头评测 · B 组（direct 打分奖励 GRPO） · TB-dev 训练任务 15 + 留出任务 9 · 各 16 次 · Terminus-2 chatml |
| 2026-12-10 | `keyturn-scratch-eval-b-ep1` | 关键 turn | evaluation | succeeded | result.json | LoRIF · 关键 turn GRPO B 第 1 个 epoch（10/30 步）从头评测 · 留出任务 9 × 16 · Terminus-2 chatml · 检验优化过度 |
| 2026-12-10 | `keyturn-scratch-eval-base` | 关键 turn | evaluation | succeeded | result.json | LoRIF · 关键 turn GRPO 从头评测 · 基座 ColdStart-8B · TB-dev 训练任务 15 + 留出任务 9 · 各 16 次 · Terminus-2 chatml |
| 2026-12-10 | `keyturn-scratch-eval-bc` | 关键 turn | evaluation | succeeded | result.json | LoRIF · 关键 turn GRPO B-center（优势不按组标准差放大）最终模型从头评测 · 训练任务 15 + 留出任务 9 · 各 16 次 · Terminus-2 chatml |
| 2026-12-10 | `keyturn-scratch-eval-bc-ep1` | 关键 turn | evaluation | succeeded | result.json | LoRIF · 关键 turn GRPO B-center 第 1 个 epoch 从头评测 · 留出任务 9 × 16 · Terminus-2 chatml · 与 B 第 1 个 epoch 对照 |
| 2026-12-10 | `keyturn-scratch-eval-traj` | 关键 turn | evaluation | succeeded | result.json | LoRIF · 普通（轨迹级）GRPO 从头评测 · traj 组（keyturn-trajgrpo 合并模型）· TB-dev 训练任务 15 + 留出任务 9 · 各 16 次 · Terminus-2 chatml |
| 2026-12-10 | `keyturn-trajgrpo` | 关键 turn | training | succeeded | — | LoRIF · 普通（轨迹级）GRPO 对照 · ColdStart-8B LoRA · 基座从头评测轨迹（训练任务 15 × 16）· 4×H200 · 3 epoch（accum=ceil(N/11)，约 33 步，与 A 对齐） |
| 2026-12-10 | `keyturn-trajgrpo-smoke` | 关键 turn | training | succeeded | — | LoRIF · 普通（轨迹级）GRPO 冒烟测试 · ColdStart-8B LoRA · 基座从头轨迹快照（约 50 条）· 4×H200 · 1 epoch（accum 24 轨迹，最多 4 步） |
| 2026-12-10 | `keyturn-trajgrpo-smoke2` | 关键 turn | training | succeeded | — | LoRIF · 普通（轨迹级）GRPO 冒烟测试 v2（截断调用不进 loss）· ColdStart-8B LoRA · 基座从头轨迹快照 · 4×H200 · 2 epoch（accum 24，最多 8 步） |
| 2026-12-10 | `verifier-timeout-diagnosis` | 基线评测 | analysis | succeeded | result.json | 诊断 · TB-dev verifier 超时（VerifierTimeoutError）来源：联网安装卡住 vs agent 行为 |
| 2026-12-11 | `keyturn-offline-fix` | 关键 turn | analysis | succeeded | result.json | LoRIF · 离线 GRPO 修正检验 · traj 设置：修正目标函数 1 epoch / RFT 基线 / 原目标函数第 1 个 epoch / 基座 · 从头评测 24 任务 × 16 |
| 2026-12-11 | `keyturn-scratch-eval-rft` | 关键 turn | evaluation | succeeded | result.json | LoRIF · RFT 基线（只用通过轨迹 SFT，1 epoch）从头评测 · 训练任务 15 + 留出任务 9 · 各 16 次 · Terminus-2 chatml |
| 2026-12-11 | `keyturn-scratch-eval-tfix` | 关键 turn | evaluation | succeeded | result.json | LoRIF · 轨迹级 GRPO 修正目标函数（1 epoch）从头评测 · 训练任务 15 + 留出任务 9 · 各 16 次 · Terminus-2 chatml |
| 2026-12-11 | `keyturn-scratch-eval-traj-ep1` | 关键 turn | evaluation | succeeded | result.json | LoRIF · 轨迹级 GRPO（原目标函数）第 1 个 epoch 从头评测 · 训练任务 15 + 留出任务 9 · 各 16 次 · Terminus-2 chatml |
| 2026-12-11 | `keyturn-trajgrpo-fix` | 关键 turn | training | succeeded | — | LoRIF · 轨迹级 GRPO · 修正目标函数（dual-clip + 负样本序列屏蔽 + 无偏 KL）· 1 epoch · 基座从头评测轨迹（训练任务 14 × 16）· 4×H200 |
| 2026-12-11 | `keyturn-trajrft` | 关键 turn | training | succeeded | — | LoRIF · RFT 基线（只用通过的轨迹做 SFT）· 1 epoch · 基座从头评测轨迹（训练任务 14 个、109 条通过轨迹）· 4×H200 |
