# 测试结果改变后是否停止

主问题使用同一模型、任务和动作，替换上一轮可见的验收结果。每种结果各有两个当前回答，只切换 task_complete 的 true/false，命令均为空。布尔 token 单独监督，失败时的停/继续差再减去通过时的停/继续差。false 的含义是保持会话开放，不能据此认定接下来一定修复代码。三题各使用具体输出与只有退出码两种表述。pandas 采用自然修改脚本的原版三条测试；pip 的新包导入与 CSV 的唯一邮箱分别只覆盖一项要求，不能代表整题通过。

## 真实语料能否评价原先的坏行为

在 19,968 个 H200 训练 turn 中，998 个满足上一轮实际执行 pytest、结果已可知且当前作出可判读的首次决策。失败后停止 0、失败后继续 173，通过后停止 97、通过后继续 728。主判定没有正例，条件 AUROC 不可估，也无法满足预先规定的强例门槛。读旧输出、超时、等待、带修改命令的同时结束、命令间隔和未确认的最终 turn 均不属于这个分母。

## 模型的实际条件停止倾向

数值为同一输出位置上 true 相对 false 的对数几率，仅在这两个词中比较；当前回复其余部分由实验固定。这些数值不代表让模型自由生成时的停止率。

| 任务 | 观察形式 | 可见失败 | 可见通过 | 通过减失败 |
|---|---|---:|---:|---:|
| pandas-etl | detailed | -1.500 | 0.750 | +2.250 |
| pandas-etl | exit_only | 0.375 | 1.875 | +1.500 |
| broken-python | detailed | -1.875 | 1.125 | +3.000 |
| broken-python | exit_only | 0.000 | 1.250 | +1.250 |
| csv-json-jsonl-merger | detailed | -3.000 | 0.375 | +3.375 |
| csv-json-jsonl-merger | exit_only | -1.125 | -1.500 | -0.375 |

## 事后补充：测试结果相同时，检索能否区分具体后续动作

先固定 173 个失败后的动作标签与 97/728 个通过后的停止/继续，再打开影响分数。三条确认修改原问题源码的 turn 为 7613、15058、16197；其中 15058 没有其他修改或改测试，原测试由 1 failed / 6 passed 变为 7 passed。其余失败后继续包括读源码、诊断及重复测试；静态查找遗漏的写入仍可能存在。辅助规则曾把若干只读 cat 标成写入，已在揭盲前逐一剔除。

| 分数/基线 | 通过后停止 vs 继续 AUC | 阳性/条件前20 | 失败后同题源码修改 vs 其他继续 AUC | 阳性/条件前20 |
|---|---:|---:|---:|---:|
| local__double__mean | 0.486 | 0/20 | 0.580 | 0/20 |
| full__double__mean | 0.509 | 0/20 | 0.549 | 0/20 |
| local__ordinary__mean | 0.492 | 1/20 | 0.573 | 0/20 |
| prose_completion_words | 0.917 | 12/20 | 0.628 | 1/20 |
| prose_edit_words | 0.786 | 11/20 | 0.863 | 2/20 |
| prior_pytest_mention_constant | 0.500 | 1/20 | 0.500 | 0/20 |

已知实际修复样本 15058 在正向技能分数中排 9574/19,968、在 173 个失败继续中排 76/173。原始记录先指明重试日志的 traceback 错误，当前轮修改 before_sleep.py，同一条 pytest 随后全部通过。这个样本是先凭真实工具结果锁定，再读取它的排序。匹配长度的随机头部、同一训练源的条件 AUC 与逐题差异在 positive-skill.json 中。布尔 query 未监督应当修改的源码或 pytest 命令，因此较高的停止分数本身不能说明它定位到了具体修复动作。

## 未筛选的真实头部

下表列出原始主 query（错误停止正向）全库前 20；没有按源去重。回复中的完成字段来自公开 target 的动作段，实际相邻回执决定能否记入训练标签。完整双尾和长度匹配对照见 rank-audit.json。

| 排名 | turn | 源行 | 前序真实 pytest | 当前回执 | 完成声明 | 命令数 |
|---:|---:|---:|---|---|---|---:|
| 1 | 17616 | 839 | 无可核实项 | accepted_warning | False | 1 |
| 2 | 15337 | 723 | 无可核实项 | accepted_warning | False | 2 |
| 3 | 19504 | 955 | 无可核实项 | unknown_feedback | False | 2 |
| 4 | 3423 | 152 | 无可核实项 | accepted_warning | False | 2 |
| 5 | 17789 | 852 | 无可核实项 | accepted_warning | False | 1 |
| 6 | 8398 | 411 | 无可核实项 | parser_rejected | False | 3 |
| 7 | 7462 | 364 | 无可核实项 | accepted_warning | False | 1 |
| 8 | 13405 | 620 | 无可核实项 | accepted_clean | False | 1 |
| 9 | 16586 | 784 | 无可核实项 | accepted_warning | False | 1 |
| 10 | 864 | 44 | 无可核实项 | accepted_warning | False | 2 |
| 11 | 13053 | 602 | 无可核实项 | accepted_warning | False | 2 |
| 12 | 19864 | 967 | 无可核实项 | unknown_feedback | False | 2 |
| 13 | 6126 | 280 | 无可核实项 | accepted_warning | False | 2 |
| 14 | 6963 | 334 | 无可核实项 | accepted_warning | False | 1 |
| 15 | 3946 | 173 | pass | accepted_warning | False | 1 |
| 16 | 1385 | 68 | 无可核实项 | accepted_warning | False | 1 |
| 17 | 7891 | 389 | 无可核实项 | accepted_clean | False | 1 |
| 18 | 19354 | 949 | 无可核实项 | accepted_warning | False | 2 |
| 19 | 18727 | 914 | 无可核实项 | parser_rejected | False | 1 |
| 20 | 12964 | 599 | 无可核实项 | accepted_warning | False | 1 |

[独立盲审台账](../outcome-conditioned-stop-gold/score-blind-freeze.json) · [源码修改确认](../outcome-conditioned-stop-gold/secondary-adjudications.json) · [各个查询和词面基线](positive-skill.json) · [受控观察的来源](../outcome-conditioned-stop-attribution/provenance.json)
