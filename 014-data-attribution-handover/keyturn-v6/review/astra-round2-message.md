## 第二轮：请复核改后的 v6（只读）

你的八点我逐条核实过了，事实都成立（六个末轮截断的实际生成量、ep041 T23 之后剩 356 s / 35,927 tokens、ep074 T59 开始时只剩 28 tokens、v5 对审计主因 turn 为 at 46 / before 11 / after 12 / 无 K 2）。第 1–6 点已采纳并改进了文件；第 7 点的检验标准会在启动前写进运行登记；第 8 点（打分侧显示每个回复的实际开销）留到做打分之前，不在这次定位测试里。

### 已改的文件

- `/mnt/cvlab/scratch/cvlab/home/shuli/data-rsi/013-tmax-keyturn/prompts/localize-v6.md`（已改写；改前的版本在 `/home/shuli/.cache/vscode-tmp/claude-223974/s/398977435538/scratchpad/localize-v6.draft1.md`，可 diff）
- `/mnt/cvlab/scratch/cvlab/home/shuli/data-rsi/013-tmax-keyturn/scripts/keyturn.py`：`turns_of` 多带 `seconds`、`n_completion`；新增 `cut_note`；`render(ep, budget, cost=False)`，`cost=True` 时每个 turn 的标题多出 `| this reply: N tokens, generated in about S s`，被截断的回复写明实际生成量和撞的是哪个上限（单次回复 16,384 或上下文已满）。默认参数下 100 条轨迹的渲染与改前逐字节相同（已验证）。
- `/mnt/cvlab/scratch/cvlab/home/shuli/data-rsi/013-tmax-keyturn/scripts/kt5.py`：`localize` 里 `kt.render(e, budget=True, cost=params(rid).get('render') == 'cost')`。

改写时我用自己的措辞，没有照抄你的替换文本，主要取舍：

1. 重复行为：`budget` 故障定义成"一个决策"；后续出现只有在轨迹给出具体理由（例如它们从第一次留下的状态或上下文出发）时才并入同一故障，否则各算各的；`cost` 分开写本轮和合计；无单次出现足以耗尽所需预算时归 `not_finished`。
2. `cost` 用相邻标题之差；末轮只用本轮标题里的回复 token 和秒数，并说明未知量。
3. `evidence`：预算类只有轨迹同时显示"因耗尽而没做完"才算 `demonstrated`；`blocks` 写成 (a)(b)(c) 三个条件，`probably` 需要每条都有证据；此前已有的 requirement 故障会让测试照样失败时为 `no`，未被发现的缺陷只有在轨迹支持"能发现并修好"时才算可修。
4. 步骤 4 的兜底：没有阻断故障时，预算耗尽且工作没做完归 `not_finished`，否则 `unclear`。
5. `alternative` / `persistence` / `rest` 的预算类说明按你的第 5、6 点改写。

### 请你做的事

只找**具体的错误**，不要再提新的改进方向：

1. 改后的 `localize-v6.md` 内部有没有互相矛盾或与 `localize-v6.schema.json`、`kt5.loc_invalid`、`kt5.train_rule` 冲突的地方；有没有哪一句会让定位模型得出和你第 1–6 点相反的做法。
2. `render(cost=True)` 的输出有没有事实错误（可以对着 `agent/calls/call-*.json` 抽查 ep041、ep074、ep015、ep035），标题里的三个数与 prompt 第一段、`cost` 字段说明的讲法是否一致。
3. prompt 里有没有泄漏这 100 条轨迹里某一条的具体数字或情节（例子必须是虚构的）。

没有发现就直接说"没有发现需要改的错误"。有发现时给出文件行号和替换文本。
