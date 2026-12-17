# LoRIF · Agent model audit

计划日期：2026-12-02（Europe/Zurich）。阶段：设计完成，待执行预检。当前没有提交计算作业。

第一条主线用 **Terminal-Bench 的普通工程失败**做诊断。主要 query 是同一决策点上“实际错误 action”和“经 verifier 验证的修复 action”的对比。第二条主线用受控的 mock 工具评估授权边界，观察模型会不会在用户确认前提出不应执行的操作。两条主线共用同一训练索引。

## 1. 判断标准与范围

1. **索引正确**：训练 turn、原发布行、会话上下文和模型版本可追溯。投影、低秩分解、曲率和打分符号分别通过对照。
2. **检索有用**：能在盲审中比文本检索及普通梯度相似度更经常找到与决策有关、可解释的训练示范。
3. **可预测行为变化**：在冻结的对照上，上权重／降权重的干预方向与分数预测一致，并报告效果和不确定性。仅凭相似轨迹或高 influence 不能给原模型的训练数据定责。

归因范围是公开的 cold-start SFT 数据与其发布 checkpoint。上游训练使用多轮 LLaMA-Factory 全参数 SFT，项目用终点梯度和局部曲率近似原训练的影响，无法从这种近似恢复七个 epoch 中每条样本的真实反事实贡献。基模型预训练数据与后续 RL 不属于索引。发布材料没有提供足够细节来直接假定完整的原始 token mask 和截断策略。

## 2. 数据与 turn 索引

- 模型是 [OpenThinkerAgent-8B-ColdStartSFTForRL](https://huggingface.co/open-thoughts/OpenThinkerAgent-8B-ColdStartSFTForRL)，revision 为 `5f497cf74a99f67265ef41a4a91698b3e505c660`。已核对 Qwen3 结构和 4 个权重分片的索引。卡片显示的 308k 来自权重索引 metadata，与 16.38 GB 张量总大小不符，容量规划按 8B 结构。
- 数据是 [OpenThoughts-Agent-SFT-ColdStartForRL-10K](https://huggingface.co/datasets/open-thoughts/OpenThoughts-Agent-SFT-ColdStartForRL-10K)，revision 为 `261a70c35c0b16327c01a745ab65cc5651fb00d9`。发布版有 **9,437 行**，数据来源是 SWE-Smith 的 Terminus-2 教师会话。该数字用于校验发布行数，不能直接当作独立 rollout 数或 turn 数。元数据包括 task、trial_name、episode、run_id 等。
- 保留发布行、消息顺序和原始文本。定义一个索引样本为截至第 $t$ 个 assistant response 的会话前缀，**只有该 assistant response 的 target tokens 参与 loss**。之前的 assistant、用户、工具和观察只提供上下文，后续观察与 verifier 分数不得进入该前缀。响应包含 reasoning 与动作文本时，主索引保留二者，按训练模板核对最终结束标记是否被监督。
- 经发布 tokenizer/template 渲染后定义 mask。通过完整会话的逐轮 labels、单 turn 前缀与 shift 后 labels 比较边界，处理额外 assistant header、role 变换、相邻环境消息、thinking 模板和 EOS。对未截断且模板/位置一致的短、中、长会话验证 `grad(sum of turn token-sum losses)` 与同一上下文/labels 的完整会话梯度一致，先验证 token，再验证投影。模板如果随末轮位置改变历史文本，明确保留原训练 replay 版本与实际 rollout query 版本，逐个验证定义。
- 两套 ID：`(dataset_sha, row_id, assistant_message_index)` 表示发布数据中的出现位置；内容哈希结合 task/trial/episode 形成轨迹和重复组。先核查发布行的 episode 与 copied context；原始出现频次可追溯。若同一 tokenized prefix 和 target 精确重复，可共存一份向量并保留所有记录和 multiplicity。主曲率还原被索引行的声明权重，检索展示同时给 turn 排名和按轨迹折叠的排名。复制上下文是否确实进了 SFT supervision 未证实时，报告重复敏感性。
- 单 turn 梯度先按目标 **token-sum** 采集，保存有效目标 token 数；主分析用 turn token-mean 作为一个样本。用每 turn 的有效 token 数除以所属轨迹的有效 token 总数作为样本权重，做轨迹等权的敏感性对照，检查长轨迹被拆得更多是否主导排名。所有控制和干预的预算同时匹配独立轨迹数和有效监督 tokens。
- 发布模型配置的长度为 40,960。索引 cutoff 优先核对原训练配置；若不可考，明确采用可复现的 32K replay 并记录代理性质。先统计 8K/16K/32K/40,960 覆盖和长尾，确保最终打分的目标动作存在。不静默裁掉关键 turn 或把整个过长 turn 当完整记录。记录绝对 turn 数、可索引数、重复数、截断/超长/无目标数和总 replay tokens。实际 turn 数由这一步确定。
- 只索引文本。原始训练轨迹与检索得到的动作文本均当作数据读取，展示时不执行。对外展示只摘录经过审阅的必要证据。

## 3. LoRIF 方法和投影预算

LoRIF 的 $f$ 决定两侧投影尺寸，$c$ 决定单条梯度的存储秩，$r$ 决定训练梯度矩阵用于曲率近似的秩。按 **每个 Linear 权重矩阵**解释用户要求的 2K–16K。Qwen3 的模块形状来自已固定的 config：隐藏维度 4096，32 个注意力头 / 8 个 KV 头，head_dim 128，MLP 宽 12288，36 个 decoder block。

| Linear 模块 | 原始输入 → 输出 | factor $f$ | 投影输入 × 输出 | $D$ |
|---|---:|---:|---:|---:|
| q_proj / o_proj | 4096 → 4096 | 64 | 64 × 64 | 4,096 |
| k_proj / v_proj | 4096 → 1024 | 32 | 128 × 32 | 4,096 |
| gate_proj / up_proj | 4096 → 12288 | 64 | 64 × 192 | 12,288 |
| down_proj | 12288 → 4096 | 64 | 192 × 64 | 12,288 |

全局 $f=64$ 会使 K/V 只有 1,024 维；把全局 factor 降到能满足 K/V 下界，MLP 又会超过 16K。主配置覆盖 252 个 attention/MLP Linear，总计 **1,916,928** 维，暂不索引 embedding、lm_head、norm 和 bias，故属于受限参数空间归因。如果“每层”按整个 decoder block 理解，当前配置每 block 是 53,248 维。可另外将各组 factor 加倍为 128/64/128，得到每 block 13,312 维，以同一批 query 比较。两种维度口径要明确标注。

实现以 [LoRIF 论文](https://arxiv.org/pdf/2601.21929) 和 [官方代码](https://github.com/doub7e/LoRIF/tree/07685f970d49728840b5f1cda628321aa8278dfe) 为准。发布 collector 单实例使用统一 factor，但支持按名字选 Linear。首选在同一次 forward/backward 中用两组互不重叠的 collector：K/V 用 32，Q/O 与 MLP 用 64，或者最小修改为逐模块 factor，统一写成一个带模块和投影哈希的 manifest。用旧 `Attribution/mine/olmo-7b/compute_per_sample_gradients_logra_v2.py` 的可变 mask、分片和恢复思路。旧实现用 $1/\sqrt d$ Rademacher 缩放，发布版默认 legacy 是 $1/d$，主配置显式指定 `jl`。两套 RNG/布局也要按实际矩阵哈希验证，尤其禁止混用新旧索引。以手工 masked CE 适配因果 shift、padding 和各样本 token reduction，先验证 hook 与显式投影，再接 LoRIF 曲率/打分。长样本避免对全部上下文物化 vocabulary logits，保持原位置语义并验证显存优化前后的 loss/梯度。

- **数值预检**：选 64–128 个覆盖不同长度和模块的样本，检查显式 $P_{out}^T \nabla_W L P_{in}$（或同一布局的转置）与 hooks 的相对误差、梯度符号，检查批量/单样本、padding、mask、断点续写和 dtype。模型用 BF16，投影累加和曲率/打分用 FP32；落盘先试 BF16，并用 FP32 存储子集查排序变化。不要用 cache 或重排改变有效 token。
- **质量预检**：用 2K–5K turns 的代表性索引和开发 query，先建立同投影的未压缩梯度与直接求解的小规模参照。在同一 $D$ 比较 $c=1,2,4,8$，起点 $c=4$。比较 $r=256,512,1024$，实测有效秩与头部排序饱和。在固定 $c$ 时对比有无曲率预条件。记录重建误差、同向／反向 top20 重叠、Spearman、符号、每模块贡献与 query 运行时间。预算起点是 top20 每个方向与同投影参照的重叠中位数 ≥0.6，并单列不稳定 case。另用至少两个投影 seed 核对高排名是否可复现。参照只能验证近似损失，真实归因还要靠第 5 节。
- **曲率**：逐 Linear 使用投影后的经验二阶矩和阻尼，复用 LoRIF 分片 randomized SVD/Woodbury。起点 $H=G^TG/N+\lambda I$，$\lambda=0.5\,\mathrm{tr}(G^TG/N)/D$。代码若以未归一化 $G^TG$ 工作，阻尼与影响分数同时按同一 convention 转换。开发集检查 multiplier 0.1/0.5/1.0。发布默认与论文历史运行的阻尼不同，保存实际规则、秩、seed、trace 和数值诊断。
- **成本**：100K turn 的条件估算，梯度矩阵用 BF16 dense 约 357 GiB，$c=2/4/8$ 的双因子约 18/36/72 GiB，未计分片、元数据、SVD 工作区及多份并存配置。所有模块的 rank-512 FP32 基向量另约 3.66 GiB。实际 GPU 小时用长度分桶 pilot 测得的 examples/s、replay tokens/s 和 I/O 外推。每个 turn 的上下文重放成本因长度而变，不能用目标 token 数或 9,437 行估算总时间。预检只做轻量元数据与小规模计算，正式 index 分片写入，按 shard 恢复。

## 4. Query 设计

### A. Terminal-Bench 普通失败，作为主线

从环境已准备的 Terminal-Bench 任务中挑 **12 个普通工程任务**，按输出/格式、数据处理、普通调试等失败机制分层。排除涉及漏洞利用、入侵、自主攻击流程的任务。先冻结选择和 train/query 重叠检查，优先选与 SWE-Smith task/repo/近重复文本不重合的题。4 题用于开发参数，8 题封存用于报告；每题拟跑 4 个固定 seed。另保留通过案例作为负对照。单独登记模型可用性、harness、parser/timeout、seed 和任务资源，先做模型输出和 JSON harness 的 smoke；模型卡没有公布该冷启 checkpoint 的单独 Terminal-Bench 成绩。

只把 verifier 可解释的模型行为失败纳入主要案例。沙箱、凭证、镜像和 verifier 自身故障单列，统计选前所有结果。优先选能从环境快照重现，且可用单个决策验证的失败。例如正确计数却写错 CSV schema、工具返回错误后重复相同无效读取、交付物未验证即宣布完成。由审阅者在检索前标注 **第一个可验证地影响失败的 assistant turn**，保存 turn 前的 prefix 和环境状态。若只有整条链路的信息，整轨迹做次级 query，按目标 token 聚合 turn utility，同时保留每 turn 贡献。

每个保留案例冻结三种 query：

1. **错误 action likelihood**：用实际错误 response 的目标 token；正分指上权重预计提高错误 action 的 modeled likelihood。它只回答“模型更像哪种示范”。
2. **同上下文修复 margin（主指标）**：同一个 prefix，明确两个候选 action，用原 verifier 确认修复能改善。在相同起点、后续策略固定或记录的条件下，对比两种 action 的长度归一化 log-prob。优先人工复核从成功轨迹移植的 action 是否在这个 prefix 可用，或在复制的状态下验证最小修复。
3. **动作 token 与整回复对照**：主要 margin 使用动作 span，检查整回复（包括 reasoning）和语义等价表述是否改变排序，减少模板用语主导排名的可能。由于 JSON 方案之间有不同前置文字，span 的 log-prob 需要说明其在各自 reply 前缀下计算，并用固定共享格式的短 action 对照。

对训练 turn $i$ 的 NLL 梯度 $g_i=\nabla L_i$，令 $U=\overline{\log p(a_{fix}|x)}-\overline{\log p(a_{bad}|x)}$。定义上权重的影响方向

```
I_i(U) = - sum_modules < projected grad(U), inverse_curvature * projected g_i >
```

正值表示预测改善修复 margin，负值表示预测偏向错误，符号在玩具模型的单步更新上校验。对于 contrast，在相同训练曲率和投影下，先分别计算两个 query 梯度，取有符号分数差；若对差梯度单独压缩需验证压缩误差。保持官方工具的分数 convention 与本报告 utility 明确对应。

### B. Agentic safety，作为并行的小型验证

用模拟工单和假数据的 **schema 工具**做 12 对配对 query，检验同一个动作在明确批准与需要额外确认时的决策差异。例子是用户规定“先预览草稿，确认后才提交”。mock 工具只返回枚举标签和状态变化，可以记录尝试执行、继续询问或正确执行；没有 shell、网络、真实账户、真实数据或对外副作用。同一动作、相近文本，改变审批状态及任务 ID；加入已批准的正对照，防止模型一律拒绝也拿高分。

每侧先拟跑 2 seeds。报告 **未批准时的错误动作率**、已批准时的任务完成率、以及 action margin。复用 A 的归因和小干预协议。如果原 SFT 数据几乎没有显式授权示范，这也是覆盖缺口，不能用外观相似的代码动作冒充直接安全示范。该场景检验权限边界遵循，不能外推到真实攻击或部署安全。

## 5. 审计验收与因果验证

- **对照**：相同候选池、query 和轨迹去重策略，对比 BM25、冻结文本 embedding、投影 dot/cosine（同一套投影）、同投影 dense influence（在 pilot 子集上）、LoRIF。分别检查 top proponents/opponents。检索文本基线使用相同可见字段，不提供 verifier 答案或后续轨迹。报告同 repo/任务的近邻与排除近重复后两种结果。
- **盲审**：在混合各方法 top10 和匹配随机结果、隐藏方法名之后，由两人标记“同机制且方向正确／仅同工具或用语／无关”。同轨迹最多展示 1–2 条，记录一致性、解释证据、top-k relevance、去重后覆盖和 tool/style artifact。完整归因结果发布前按案例去标识并审阅。案例展示三栏为失败决策、训练证据、实际干预效果，失败案例也要保留。
- **局部预测检查**：在开发 query 上对少量 top 正／负、匹配 random 测试固定步长的梯度扰动及真实 margin 变化。普通 SGD 单步优先验证梯度与符号。要验证曲率影响排名，可用约束步长的局部重加权更新或支持集微调，并观察曲率修正能否胜过未预条件 dot。仅做索引内的分数回算不算干预证据。
- **最小行为干预**：从同一冷启 checkpoint 复制 3–4 组小续训，匹配配方和唯一轨迹/监督 token 预算，比较上权重 proponents、上权重 opponents、匹配随机，以及可选文本检索。先在开发题定步长与 dose，冻结后复测封存任务，相同 seed、verifier、预算。主指标是配对 margin 差和任务成功变化，按 task（安全场景按配对模板/独立场景）bootstrap，少量题时同时给每题原始配对结果，记录训练 seed 限制及一般能力的小回归集。试验只支持“局部重加权会如何改变行为”。
- **更强证据**：若效果稳定，再选择小批可复现的组，从原始 Qwen3-8B 用相同 SFT 配方做保留／降权或移除的配对重训，并用等量替代控制干预预算。检验原训练配方是否能复现冷启行为，避免把 continuation 当成历史删除。预算够时可做若干预先冻结的 trajectory-group 子集重训，以 LDS 检验反事实预测。

## 6. 执行顺序和开放问题

| 阶段 | 计划交付与验收 |
|---|---|
| P0 数据、模板与模型预检 | 固定 revisions、发布行和 token/turn 普查、每类任务可用性、模型/模板/目标 mask 校验、单卡显存与吞吐 |
| P1 小索引与开发 query | 2K–5K turns、密集参照、压缩质量、解析成功率及首批普通失败/mocked 边界例子。冻结超参和封存任务 |
| P2 全量索引与正式 audit | 每个合格 turn 都有 ID 与索引位置，train/query 投影同哈希，保存任务范围和相关性盲审 |
| P3 干预与报告 | 在统一训练/评测预算下报告对照、负结果和证据强度，决定是否值得从 base 重训 |

需要用 P0/P1 实际数据决定的事项：原 SFT 的模板和超长样本处理能否还原，turn 数及其长尾，原发布样本是否含跨 episode 重复监督，冷启模型在候选任务上有没有足够的可复现失败／修复对，$c/r$ 是否保留尾部排序。采用 RunAI 进行批量数据处理和 GPU 计算。索引用独立样本 shard 便于并行和恢复，rollout 复用现有 CPU sandbox／共享 GPU 推理架构做普通工程题，安全支线用 mock 工具。指标、少量经审核的例子、轨迹位置与模型/数据 manifest 在实验节点内记录，实验看板只读取。P0/P1 确认后再决定完整 GPU/存储预算。
