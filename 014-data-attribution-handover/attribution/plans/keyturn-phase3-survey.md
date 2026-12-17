# 关键 turn 打分奖励 RL：正式实验前的调研（2026-12-13）

状态：调研笔记，尚未定方案。数字均为论文自述；标 [摘要] 的来自网页抓取时模型生成的摘要，未逐字核对。

## 目标场景（用户 2026-12-13 重申）

- 每个任务只有一条（失败）轨迹，没有对应环境（例如真实线上日志）。
- AI agent 定位关键 turn → 策略在该 turn 的前缀上重采样多个回复 → AI agent 给这些回复打分 → 分数作奖励，只在该 turn 上做 RL。
- 训练阶段不能用环境：不能续跑，不能用 verifier 判重采样的回复。环境只用于（a）每个训练任务采一条日志，（b）评测。
- 用环境的做法（关键 turn 真实结局奖励、在线轨迹级 RL）只能作为上界参照。

## 最接近的已有工作

| 工作 | 步级信号 | 训练时要环境吗 | 候选动作来自 | 目标 | 模型 / benchmark |
|---|---|---|---|---|---|
| CSO, 2602.03412 | Claude 3.7 当 PRM 筛关键步（策略分 < 0.45 且专家分 > 0.65），再在真实环境续跑验证 | 要（验证）。"不验证"消融不要 | 专家 Claude 3.7，k=5 | DPO（专家成功动作 vs 策略失败动作） | CK-Pro-8B（Qwen3-8B SFT）；GAIA-Text-103、XBench |
| HinT-SD, 2605.17873 | 策略自己读失败轨迹，选 ≤3 个失败相关步并写反馈；教师 = 同一策略 + 反馈 | 只用来采失败轨迹（在线，每任务 4 次 × 15 epoch） | 不采样，蒸馏分布 | 选中步上的 reverse KL | Qwen3-4B-Instruct-2507；BFCL v3 多轮（Base + Long Context，5:1:4 划分 [摘要]）、AppWorld；代码 github.com/wgcyeo/HINT-SD |
| SDPO（Hübotter 2026） | 同上，但对整条失败轨迹蒸馏，不选步 | 同上 | — | 蒸馏 | HinT-SD 的 baseline |
| OpenClaw-RL, 2603.10165 | PRM 用"下一状态"（用户回复、工具输出）给每个 turn 投票 ±1/0，并写 hint | 线上交互，不能重置 | — | GRPO + hint 条件蒸馏 | Qwen3-4B/8B；模拟用户 |
| HCAPO, 2603.08754 | 策略在"已知成功结局"条件下对已执行动作的似然比 | 在线 rollout；不重执行 | — | GRPO，Q 值重加权 | Qwen2.5 1.5–7B；ALFWorld、WebShop、搜索 QA |
| SRFT, 2605.10674 | Claude 4 Sonnet 给失败轨迹逐步标 good/harmful/unnecessary（不告诉它结局） | 不要，纯日志 | — | SFT，harmful 步不计 loss | Qwen2.5-Coder-32B；SWE-smith 轨迹 → SWE-bench Verified |
| AgentHER, 2603.21357 | 把失败轨迹的目标改写成它实际完成的目标 | 不要，纯日志 | — | SFT / DPO | Qwen2.5 等；WebArena（612 训练 / 200 留出）、ToolBench |
| PivoARL, 2607.03702 | 策略自己反思定位最早出错 turn，从该处在环境里重试 | 要 | 策略 | GiGPO + 反思奖励 | Qwen3-4B；ALFWorld、WebShop 等 |
| Turn-BoN, 2611.06868 | 每个 turn 采 N 个候选，现成 LLM 选一个执行 | 只在推理时 | 策略 | 不训练 | TB 2.1；Qwen3.6-35B 47.5 → 52.8（N=4）/ 55.2（N=8）[摘要] |
| RULER（OpenPipe ART） | LLM 对一组完整轨迹排序 | 要（rollout） | 策略 | GRPO | Qwen2.5 小模型 |
| Simia, 2511.01824 | LLM 模拟环境反馈 | 不要真实环境 | 策略 | 模拟环境里 RL | — |
| ACE 2510.04618 / GEPA / ReasoningBank / RulePI 2607.20668 | 从失败里总结文本规则，不改权重 | 不要 | — | 无 | RulePI：7B 模型上学到的规则不稳定优于固定 prompt |

关键数字：
- CSO 表 3（GAIA）：SFT 基线 35.9；PRM + 验证 49.5；不验证 43.6；不用 PRM 48.5。数据来源消融：专家成功 + 策略失败 49.5，策略 + 策略 42.7。Step-DPO（同一 PRM 的稠密步级 DPO）38.9，RFT 34.9。
- HinT-SD 表 1（BFCL v3 Avg@4）：初始 25.94，SFT 28.44，GRPO 31.56，SDPO 30.78，OpenClaw-RL 28.28，HinT-SD-Multi 41.88。AppWorld：5.98 → 18.46。
- SRFT：基座 7.0，全量蒸馏 28.5，RFT 30.9，SRFT 32.2（比 RFT +1.3 [0.4, 2.3]）。critic 标 harmful 的 F1 只有 0.38。
- 失败归因 benchmark（Who&When）：步级定位准确率最好约 46%（算法生成）/ 29%（人工）。

空白：没有找到"策略自己在定位出的 turn 上重采样 + LLM 不执行直接打分 + 在该 turn 上做 RL + 固定日志、全程无环境"的工作。各部件分别存在。

## Baseline 候选

同样信息、不用环境（直接竞争者）：
1. 基座。
2. 文本规则（不改权重）：同一评审模型读同一批失败日志，总结规则放进系统 prompt（ACE / GEPA 式）。
3. 教师改写：评审模型在同一关键 turn 直接写出修正动作 → SFT，或 DPO（修正 vs 原动作）。即 CSO 去掉验证。最危险的 baseline。
4. 事后反馈自蒸馏（HinT-SD 式）：在同一关键 turn 给策略加上评审反馈，把有反馈的分布蒸馏回无反馈的策略。不重采样、不打分。
5. 逐 turn 打分不定位（OpenClaw-RL / SRFT 式）：评审给日志里每个原始动作打分，逐 turn 加权或屏蔽。
6. 本方法的消融：随机 turn 代替定位 turn；只取最高分做 SFT；最高 vs 最低做 DPO；采样数 N。

用环境的上界：
7. 关键 turn + 真实结局奖励（原 A 组）。
8. 在线轨迹级 RL（终端方向可直接评测已发布的 TMaxxx/tmax-9b-v1.1 各步检查点，不用自己训）。
9. 日志里成功轨迹的 RFT（如果日志含成功轨迹且知道成败）。

可选：AgentHER 目标改写；Simia 式模拟环境；推理时在关键 turn 用评审做 BoN（评审信号的上界检查）。

## 模型 / 数据 / benchmark 候选

终端方向（TMax 生态，2606.23321，github.com/hamishivi/tmax）：
- 数据：TMaxxx/tmax-13k-v1.1-harbor，13,565 个任务，Harbor 格式，带公开 Docker 镜像，ODC-BY。9 个领域。与 Terminal-Bench 的 13-gram 重叠检查为无。Gemini-3-Flash 平均 31.5 个 turn。
- 模型：Qwen/Qwen3.5-9B。基座 TB-Lite 49.4 ± 1.9，TB 2.1 20.5 ± 1.7；TMax RL 后 65.6 / 29.6。基座在训练任务上通过率约 60% [摘要]。本地未缓存，需下载。
- harness：官方用 Vanillux（mini-SWE-agent 式持久 shell）；Terminus-2 下 TB-Lite 37.9 → 46.1。
- 对比：Qwen3-8B 基座 TB-Lite 5.0 / TB 2.1 1.1；我们的冷启动 8B 在 TB-dev 70×4 上平均 0.22，44/70 个任务 4 次全错。
- 测试：TMax 留出任务（同分布）、TB-Lite（96 个任务）、TB 2.1（88 个）。
- SETA-Env（camel-ai/SETA-Env，4,567 个，Harbor 格式，每任务一个 Dockerfile）：Qwen3-8B TB 2.0 3.1 → 约 11–12。

工具调用方向（HinT-SD 的设置）：
- Qwen3-4B-Instruct-2507（本地已有）；BFCL v3 多轮 + AppWorld；Python 模拟工具，无 Docker，评测快。
- 邻近 baseline 有公开代码和数字。训练池小（几百个任务）。

客服方向（τ²-bench）：
- 最贴近"线上日志"的叙事；需要用户模拟器。Qwen3.5-4B 63.8 → 66.7（MT-GRPO，2604.02869），Qwen3-30B-A3B 58.0 → 69.5。任务少（airline 50、retail 114、telecom 114）。

## 我们自己已有的证据

- B 组（关键 turn + 打分奖励，15 个 context × 24 回复，3 epoch）：训练任务 +0.054，留出任务 −0.090 [−0.201, 0.000]。这就是本方法的极小规模版本。
- 打分与真实结局：组内 Pearson 约 0.3，AUC 0.67；BoN-16 按分数选 0.456 vs 随机 0.353（17 个 context，样本内）。
- 评审看不看事后信息没有差别（full − prefix ≤ 0.05）。

## 来源

2602.03412、2605.17873、2603.10165、2603.08754、2605.10674、2603.21357、2607.03702、2611.06868、2604.09459（信用分配综述）、2511.01824、2510.04618、2607.20668、2606.23321、2607.10891、2601.22607、2604.02869、2606.24855。
