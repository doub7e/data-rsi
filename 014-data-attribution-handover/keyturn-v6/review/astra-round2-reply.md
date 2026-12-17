发现 5 处具体不一致，其中前两处可能影响 K 的选择；schema、`loc_invalid`、`train_rule` 均兼容，未发现轨迹信息泄漏。

1. **[CONFIRMED · MUST-FIX] `prompts/localize-v6.md:47–48`** — “Only one turn is produced anew” 与 L22–23 的 “everything from K on is produced anew” 直接矛盾。模型可能据此把 K 之后的行为当作固定事实，错误判断后续重复和独立缺陷。

   替换为：
   > Only turn K is trained. Everything from K onward is generated anew. Attribute to K only its own expenditure and the later expenditure that follows directly from that decision.

2. **[CONFIRMED · MUST-FIX] `prompts/localize-v6.md:69–72,110–113`** — 前者允许有因果联系的多次出现合并为一个决策，后者却规定没有任何单次出现足以阻断时归 `not_finished`。ep041 T23–25 如果满足前者的合并条件，两个步骤可能给出相反结论。

   将 L112–113 的末句替换为：
   > This includes a costly behaviour that occurred several times when no single decision, counting its direct consequences as defined in step 2, used up what the remaining work needed.

3. **[CONFIRMED · MUST-FIX] `prompts/localize-v6.md:77–78`** — “this covers the reply, the command and its output” 容易被理解为生成的全部 tokens 都进入后续上下文。ep035 T4 实际生成 16,384 tokens，但 T4→T5 的剩余上下文只减少 62 tokens（46,821→46,759）。ep074 T50 也生成了 651 tokens，实际只减少 124。标题数字正确，两种计量口径需要明确区分。

   替换为：
   > For a `budget` fault, report the elapsed time and the net decrease in available context between consecutive turn headings. Generated tokens can differ from the tokens retained in the next prompt. Use the heading difference for context expenditure.

4. **[CONFIRMED · MUST-FIX] `prompts/localize-v6.md:173`** — `main_cause` 要求填写 “the requirement it breaks”，与 L45 明确允许预算故障本身没有违反任何要求矛盾。纯预算 K 会被迫描述成直接违反 requirement。

   替换为：
   > `main_cause` (one sentence describing the fault and the requirement it violated or prevented the agent from completing; empty if `key_turn` is null)

5. **[CONFIRMED · OPTIONAL] `prompts/localize-v6.md:3–5`、`scripts/keyturn.py:190–193`** — 开头声称每轮都调用了工具，末轮又无条件写 “after this command”。ep015 T43、ep041 T28、ep074 T59 都没有命令，渲染却把格式错误标为命令输出。

   prompt 替换为：
   > In each turn the agent was expected to write its reasoning and call the `bash` tool with exactly one command. A reply without a valid tool call executes nothing and consumes a turn.

   末轮无命令时的标题替换为：
   > Harness message (the episode ended after this reply)

抽查四条轨迹的原始调用记录，生成量、耗时、轮前剩余预算及 `cut_note` 的截断原因均正确。L81–82 的数值例子未发现对应真实轨迹的具体组合。未调用模型，因此无法判断上述矛盾实际触发的频率。未修改文件。