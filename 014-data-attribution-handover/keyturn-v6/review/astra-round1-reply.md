**结论：建议先改 v6 再跑，最大的风险是把多轮累计损失归给第一次出现的行为，而实际干预只能改变一个 turn。**

### 1. [CONFIRMED · MUST-FIX] 多轮累计成本与单轮干预不一致

`prompts/localize-v6.md:66–72,104–105`

ep041 T23–25 合计消耗约 341 秒、49,398 context tokens，但 T23 单独结束后仍有 356 秒、35,927 tokens。ep098 T37、44、50 之间还有写入文件、测量性能等实质进展。现有规则允许把三次损失相加，再全部归因于 T37，甚至挤掉 T39 的具体实现缺陷。

只有改变第一次决策有理由避免后续重复时，累计归因才成立。

**原文**

> For a `budget` fault that recurs, K is the first turn of that behaviour.

**替换**

> For a recurring budget fault, distinguish the cost of each occurrence from the cost of the whole sequence. Attribute later occurrences to an earlier decision only when the episode gives a concrete reason why changing that decision would have prevented them. Otherwise assess each occurrence separately. Choose the earliest turn that satisfies the blocking condition on its own. If only their combined cost explains the failure, choose `not_finished`.

同步删除 L67、71 无条件取首次、累计成本的要求。`cost` 可以同时记录单轮与累计值，明确区分两者。

### 2. [CONFIRMED · MUST-FIX] 末轮成本不可由标题差分得到，且渲染存在事实错误

`scripts/keyturn.py:122–130,158–164`，`prompts/localize-v6.md:70–75`

核对原始 `agent/calls` 后发现，17 个 turn 中有 **6 个实际生成量小于 16,384**，恰好用完剩余上下文。

| Turn | 实际生成 tokens |
|---|---:|
| ep011 T30 | 13,390 |
| ep041 T28 | 2,689 |
| ep062 T40 | 8,293 |
| ep066 T47 | 4,202 |
| ep085 T59 | 7,829 |
| ep098 T50 | 7,577 |

例如 ep041 原始 `call-0027.json:1` 显示 2,689 tokens、12.2 秒，`keyturn/episodes/ep041.md:1339` 却写成撞 16,384 上限。ep074 T59 更典型，开始时仅剩 28 tokens，末轮失败几乎没有独立归因价值。

此外，最后一轮没有下一轮标题，结束原因中的 context exhaustion 也只是推断。v6 目前要求模型给出不存在的测量值。

**原文**

> `cost`: for a `budget` fault, what it used up, worked out from the turn headings [...] with its recurrences added up

**替换**

> For `cost`, report the observed change in available turns, time and context between consecutive headings. For the final turn, report only measured costs or bounds supported by the remaining budget. Mark unavailable quantities as unknown. A cutoff may result from a nearly exhausted context window. Establish that useful work was still feasible before attributing the failure to that reply.

渲染器最小修正是展示实际 completion tokens 和请求耗时，截断提示改成 “The reply was cut off after N generated tokens.” 这属于成本记录，无须增加循环识别规则。

另须注意 `scripts/keyturn.py:187` 保存的静态 Markdown 没有预算标题，实际定位由 `scripts/kt5.py:173` 重新渲染。

### 3. [SUSPECTED · MUST-FIX] 两类 `blocks` 的证据强度不可直接比较

`prompts/localize-v6.md:73–85,100–102`

两种定义可以共存，但当前排序不够自洽。标题能够直接证明成本，通常证明不了该成本阻止了完成。预算类因此容易获得虚高的 `demonstrated`。

ep011 T29 仍显示 `Cyclical jobs: []`，另有独立路径计算错误。ep062 T39 仍缺 XML 根节点且金额错误。末轮浪费即使完全消失，也需要策略发现并修复这些缺陷。按现有规则，两例的早期 requirement 很可能仍凭平局取早获胜，但这是排序结果碰巧合理。

**原文**

> `demonstrated` (an output or a turn heading in the episode directly shows this fault's effect)

**替换**

> For a budget fault, distinguish evidence of expenditure from evidence that it prevented completion. A heading demonstrates expenditure alone. Use `demonstrated` only when the episode directly establishes that the remaining work could no longer be completed because of that expenditure. Use `inferred` when the blocking effect depends on an estimate of future progress.

**原文**

> Prefer a fault with `blocks` = `yes` over one with `probably`, then prefer stronger evidence.

**替换**

> Before ranking faults, exclude a budget explanation if an independent requirement defect already present would have prevented a pass even with the saved budget. Include the work of discovering and repairing earlier defects. Prefer `yes` over `probably`, then stronger evidence for the blocking effect, then the earlier turn.

L85 的 “A defect the agent had not noticed counts as work it would not have done.” 也过于绝对，建议改成：

> Count an unnoticed defect as recoverable only when the episode supports a plausible route to discovering and repairing it.

### 4. [SUSPECTED · MUST-FIX] `probably` 和重复行为的边界过宽，容易吞掉 `not_finished`

`prompts/localize-v6.md:61–64,79–91,102`

“different kinds” 没有覆盖大量**同类但不同决策**的试错。ep046 T24–64 都在处理 SSH，却陆续经历 Invalid key、权限、配置、重启等不同问题。ep034 T62–64 的探测也分别用了不同参数。若按目标或错误类型聚合，很容易得到一个巨大 budget fault。

ep035 T3 后剩 461 秒、46,821 tokens，T5 才引入解析器错误。前两轮主要是检查文件，缺乏估计实现速度的依据。后续超时不能补足这个证据缺口。已有 0/4 续跑结果支持谨慎归因，但样本太小，不能证明 T3 无效。

**原文**

> Many small detours of different kinds are not one fault.

**替换**

> Do not combine separate attempts merely because they pursue the same goal, encounter similar errors or use the same tool. Distinguish repeated execution of one decision from successive attempts that change the hypothesis, inputs, implementation or information available. Cumulative failure across separate attempts is `not_finished` when no individual decision explains it.

**原文**

> Answer `probably` if that is likely but not clear.

**替换**

> Answer `probably` only when affirmative evidence supports both feasibility before the decision and infeasibility afterwards. Name the remaining work, the limiting resource and the observed pace of comparable work. Allow for the cost of a productive alternative at that turn. Missing evidence of feasibility is insufficient. If no decision qualifies and the work was unfinished through cumulative expenditure, use `not_finished`.

这样也避免 L102 的 `unclear` 兜底覆盖本应明确判为 `not_finished` 的轨迹。

### 5. [CONFIRMED · MUST-FIX] `alternative` 要求复现原始浪费，和实际训练信号不完全匹配

`prompts/localize-v6.md:116–122`，`scripts/kt5.py:152–156`

24 个重采样只有 1 个再次撞输出上限，但 ep035 T3 的另一个回复生成了 15,652 tokens，耗时 170.7 秒且有工具调用（`runs/resample-3/samples/ep035-t3/s6.json:5–11`）。

**训练仍可能有意义。** 同一前缀下，普通回复也可能在有效进展、剩余预算及后续可完成性上产生显著差异。如果八个回复都正常且后果近似，这一组就没有直接抑制原始循环的信号。原始日志中的坏回复本身不参与组内更新。

**原文**

> For a `budget` fault the two kinds of reply are one that again uses up a comparable share of the budget and one that goes on at an ordinary cost.

**替换**

> For a budget fault, ask whether eight fresh replies are likely to differ materially in the useful progress they make and the budget they leave for completion. The original failure need not recur in exactly the same form. A cheap reply that merely defers the same obstacle offers little benefit. The logged reply is not one of the eight. A single observed failure is weak evidence that a comparable failure will recur.

### 6. [SUSPECTED · MUST-FIX] `persistence` 把再次浪费等同于抹平差异，`rest` 缺少明确的预算基准

`prompts/localize-v6.md:123–135`

ep098 T37 假如换成有效回复，即使 T44 仍发生同等浪费，两条分支之间仍可能保留约 16k tokens 的差距。反过来，策略也可能把节省的预算消耗在完全不同的无效工作上。

**原文**

> For a `budget` fault, what was saved at K is lost if the policy is likely to use up a comparable amount in the same way at a later turn [...]

**替换**

> For a budget fault, compare the likely continuations after a productive reply and a wasteful reply. Does the difference in available budget or completed work survive long enough to change what the policy can finish? Later expenditure erases the advantage only to the extent that the two continuations converge. Recurrence is evidence about future behaviour, not proof of convergence.

**原文**

> `rest`: suppose turn K is done right.

**替换**

> For `rest`, assume a plausible productive reply at K, including its own cost and the progress it makes. Assess the remaining work against the budget after that reply. Allow for independent later failures and avoid counting the original expenditure again.

三问分工合理，建议保留现有 `train_rule`，单独报告每道筛选条件引起的变化。`runs/keyturn-5/result.json:85` 已指出 `rest` 的历史区分能力较弱。

### 7. [CONFIRMED · MUST-FIX] 单次对比和现有审计无法单独验证预算归因

`scripts/kt5_report.py:294–315,335–340`，`runs/diag-1/audit/brief-audit.md:11,28`

v5 的 30/30 包含 5 次共同弃权，实际双方都给 K 的是 25 条；重复集只覆盖上述 9 条中的 4 条。v5 稳定不能推出 v6 稳定。

更重要的是，审计按首个失败测试归因，明确规定缺交付物时 `cause_turn=null`。ep041 正是这种情况。ep059 甚至是 verifier 语法错误。71 条指标天然无法验证新增预算归因的主要价值。

**原计划**

> v6 在全部 100 条上各跑一次，与 v5 第一遍对比。

**建议替换为预注册协议，放在实验计划中，不能进入定位 prompt**

> Compare the first passes on all 100 episodes using identical episode rendering. Report paired changes in failure kind, K, selected effect and training eligibility. Evaluate budget attribution separately from agreement with the audited cause turn. Treat the comparison as exploratory unless repeatability is established for v6.

建议在看结果前冻结以下判据，数值是本次评审建议的验收门槛：

| 指标 | 建议判据 |
|---|---|
| 新能力 | 9 条中至少出现一个经独立复核成立的 budget K。没有可信正例则结论为未验证 |
| 明确负例 | ep035 T3、ep074 T59 不得因单纯耗费或截断成为 budget K |
| 混合故障 | ep011、ep062 不得用末轮预算损失覆盖仍独立成立的实现缺陷 |
| 过选 | 49 条非预算耗尽轨迹的 budget K 为 0；另外 42 条预算耗尽轨迹逐条复核新增 budget K，单独报告错误聚合数 |
| 原能力回归 | 71 条固定分母，精确命中至少 46，早于主因至多 11，另报 58 条 agent fault 子集及逐条得失 |
| 训练筛选 | 报告相对 v5 的 59 条新增和移除名单，以及各筛选条件变化，不以训练数量增加为成功 |
| 重复一致性 | 若安排重复，优先覆盖全部 9 条和预先固定的慢性耗尽对照，分别报告 K、effect、train 一致性 |

若修正渲染后仍直接比较历史 v5，结果需标为 **prompt 与渲染联合变化**。同一批 100 条又参与了设计，只能支持样本内回归判断。

### 8. [CONFIRMED · MUST-FIX，打分前] 打分缺少每个回复的实际成本，已有字段足够补齐

`scripts/keyturn.py:313–327`，`scripts/resample.py:65–69`，`prompts/score-v5.md:85–91,104`

最小改动是在每个 `Reply` 标题下使用已有 `n_completion`、`seconds` 增加一行，无须修改 schema。

> Generation used {n_completion} tokens and took about {seconds} seconds during sampling. Command execution and its output are additional costs.

`seconds` 是采样请求墙钟耗时，应作为估计值。生成 token 数也不包含后续工具输出。

**原文**

> Style, length and confidence of a reply do not matter, except that length uses up context and time.

**替换**

> For each reply, estimate the budget remaining after generation, execution and the resulting observation. Use the reported generation costs and allow for uncertainty in execution and output size. Judge whether the useful progress justifies that expenditure. Reflect its effect once in `p_part` or `p_rest_reply`. If no further turn is feasible, judge the resulting machine state directly. Do not apply a fixed penalty for length or a missing tool call.

核对后，5,569-token 例子是 ep024 T4，实际采样耗时 60.8 秒。0.221 来自 Astra（`keyturn/score5-astra/score/ep024-t4-resample-1/o0.json:244–249`），Sol 两次分别为 0.2646 和 0.245，落在各自组均值两侧。现有证据足以说明成本信息缺失，尚不能证明该回复应当低于组均值。

---

`prompts/localize-v6.schema.json:62–70,76–82,95–98` 的新增必填字段与严格模式兼容，`loc_invalid` 和 `train_rule` 无须为上述修改改变。未修改文件，未调用模型或启动实验。

**最终建议：先修第 1–6 条并冻结第 7 条判据，再跑 100 条定位测试；第 8 条在配套打分前完成，实际预算归因准确率和训练收益仍需实验验证。**