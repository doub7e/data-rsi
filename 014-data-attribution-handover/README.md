# 交接说明：数据归因（LoRIF）与关键 turn 定位 v6

快照日期：2026-12-17。本文由 AI 助手根据实验目录里的运行记录整理，没有为写这份文档重新运行任何实验。每个结论后面都给了出处，数字以出处为准。

## 1. 这个目录是什么

这是一份**只读快照**，把两处的轻量文件复制到一起，方便接手的人从一个入口读起：

| 子目录 | 来源 | 内容 |
|---|---|---|
| `attribution/` | `012-lorif-agent-audit` | 数据归因项目的全部脚本、配置、prompt、计划，以及 256 个运行的登记、结果和报告（1,219 个文件，约 12 MiB） |
| `keyturn-v6/` | `013-tmax-keyturn` | 关键 turn 定位 v6：prompt、输出 schema、运行它的脚本、测试记录、122 次定位调用的输出、两轮评审意见 |

**原件仍在原目录，实验也应在原目录里继续做。** 截至快照日，012 和 013 都还没有提交到 Git，只存在于共享存储上。

没有复制进来的大文件，都在共享存储的原目录下（宿主机路径前缀 `/mnt/cvlab/scratch/cvlab/home/shuli/data-rsi/`，RunAI 容器内是 `/scratch/cvlab/home/shuli/data-rsi/`）：

| 内容 | 位置 | 大小 |
|---|---|---|
| 模型与数据集快照、LoRIF 源码检出（commit `07685f9`） | `012-lorif-agent-audit/assets/` | 16 G |
| B300 整轨迹梯度索引（9,437 条） | `012-lorif-agent-audit/runs/trajectory-index/factors/` | 3.4 GiB |
| 按原训练 32K 截断修补后的轨迹索引（**后期实验都用这份**） | `012-lorif-agent-audit/runs/trajectory-index-32k/factors/` | 3.4 GiB |
| H200 逐 turn 索引（只完成 19,968 / 205,393 个 turn） | `012-lorif-agent-audit/runs/index/factors/` | 7.2 GiB |
| 训练集的 token 序列和 turn 对照表 | `012-lorif-agent-audit/runs/prepare/` | 0.9 GiB |
| 各运行的样本、查询梯度、日志、评测轨迹 | `012-lorif-agent-audit/runs/<运行>/` | 约 94 万个文件，总大小未统计 |
| 013 采集的 100 条失败轨迹（含每次模型调用的原始记录） | `013-tmax-keyturn/runs/collect-1/jobs/` | 未统计 |
| 013 的重采样回复、审计结果 | `013-tmax-keyturn/runs/resample-*/samples/`、`runs/diag-1/audit/audit.json` | 未统计 |
| 013 的模型资产、第三方源码 | `013-tmax-keyturn/assets/`、`third_party/` | 17 G、1.2 G |

## 2. 先读什么

| 想知道 | 读 |
|---|---|
| 归因项目做到哪了 | 本文第 3 节，然后 `attribution/experiment.json` 的 `description`（按时间写的完整结论，一大段） |
| 每个运行是什么、是否完成 | `attribution/RUNS.md`（按日期排的索引，状态已核对） |
| 某个运行的细节 | `attribution/runs/<运行>/run.json`（设计与预设判据）、`result.json`、`REPORT.md`（前期运行才有） |
| 索引怎么建、怎么读 | `attribution/INDEX.md`、`attribution/scripts/bundled_store.py`、`attribution/configs/attribution-compatibility.json` |
| 查询梯度怎么算 | `attribution/scripts/contrast_attr.py`、`hazard_attr.py`、`mcadv_probe.py`、`reinforce_probe.py` 的模块说明 |
| 关键 turn 定位 v6 | 本文第 4 节，然后 `keyturn-v6/prompts/localize-v6.md`、`keyturn-v6/keyturn-6-result.txt` |

## 3. 数据归因项目

### 3.1 问题和对象

问题：给定一个训练好的 agent 模型和它的训练集，能不能用梯度归因找出**哪些训练样本造成了模型的某个坏行为**，并用"加权或去掉这些样本再训练"来验证。

- **模型**：`open-thoughts/OpenThinkerAgent-8B-ColdStartSFTForRL`（Qwen3-8B 做 SFT 得到）。
- **训练集**：`open-thoughts/OpenThoughts-Agent-SFT-ColdStartForRL-10K`，9,437 行，每行是一条完整的 agent 轨迹，全部来自 SWE-smith 任务。
- **评测**：`OpenThoughts-TB-dev`，70 个终端任务各跑 4 次，harness 是 Terminus-2。基线平均分：chatml 版 harness 0.218，qwen3parser 版 0.153，后续都用 chatml（`runs/eval-coldstart-chatml`、`runs/eval-coldstart-qwen3parser`）。
- **归因方法**：LoRIF。对每条训练轨迹算"平均每 token 的监督损失"的梯度，在 252 个线性层上做两侧随机投影（共 1,916,928 维），每层只存秩为 4 的分解。查询时对某个行为构造一个损失，算它的梯度，和每条训练轨迹的存储梯度做（带曲率修正的）内积，得到每条训练轨迹的分数。

### 3.2 各条线和结论

本节的路径都相对 `attribution/`。运行数来自 `RUNS.md`；表里没列的还有基线评测 5 个、目标行为筛选 1 个、计划 1 个。前期（12-02 至 12-05）的线大多有 `REPORT.md`；后期的结论写在 `experiment.json` 和各运行的 `run.json`、`result.json` 里。

| 线 | 运行数 | 问的是什么 | 结论 | 从哪读起 |
|---|---|---|---|---|
| 索引与数值校准 | 21 | 投影、秩、曲率近似是否可靠 | 试点里秩 4 存储与稠密梯度的前 10 名重合中位数为 100%，但在非法转义线上秩 4 比稠密梯度低约 0.05 AUROC；原训练把超过 32K token 的轨迹截断了，1,879 行要按截断后的内容重算 | `INDEX.md`、`runs/lorif-rank-calibration`、`runs/trajectory-index-32k` |
| 单题归因（TB-dev-v2、async） | 27 | 对一道题的具体失败，能否找到教会这个错误的训练样本 | 没找到。排在前面的多是读代码、搜代码的通用 turn，与失败机制只有很弱的相似 | `runs/tbv2-turn-attribution`、`runs/tbv2-async-attribution` |
| 跨任务行为定位 | 37 | 对跨题出现的同一种行为（例如说明文字里的花括号被 harness 当成动作）做归因 | 行为的机制查清了，但检索到的训练样本不能稳定对应这个机制 | `runs/behavior-scale-comparison` |
| 同前缀重采样 | 34 | 同一段历史换随机种子，得到两种回复，用两者之差做查询 | 重复输出思考标签这一组能稳定召回同一批训练样本，但这些样本里并没有重复标签；日期错误、pip 两组不稳定 | `runs/same-prefix-audit-20261205` |
| 结果相关行为、SFT 监督分析、高分样本复查 | 44 | 高分训练样本为什么得高分；小步 SFT 能否验证 | 见各运行报告，没有形成可复用的正面结论 | `runs/top-readback`、`runs/outcome-pip-state-micro-sft` |
| **思考失控循环** | 38 | 模型的思考跑到 token 上限不结束，是哪些训练样本造成的 | **唯一有因果验证的正面结果**，见 3.3 | `runs/loop-hzstep-eval`、`runs/hazard-tokens` |
| 非法 JSON 转义 | 7 | 动作 JSON 里的非法反斜杠 | 行级检索没过预设门槛（AUROC 0.572，低于"数反斜杠"基线 0.80），但头部富集（前 50 名里有 11 个金标行）；turn 级更好（稠密 AUROC 0.731） | `runs/escape-turn-panel` |
| 关键 turn | 41 | 只有一条失败轨迹、没有环境时，能否定位关键 turn 并据此归因或做 RL | 归因用不上（见 3.3 最后一行）；RL 部分搬到了 013 | `plans/keyturn-phase2.md`、`runs/keyturn-grpo-eval` |

### 3.3 思考失控循环：哪种查询有效

对照组是"臂"：按某种排序选出 128 行训练数据，从发布模型出发只训 1 步，再测留出前缀上的循环率（发布模型 35.5%，训 1 步后各臂在 2%–96% 之间）。一个查询好不好，看它对各臂循环率的预测和实测的秩相关，以及它的排序头尾做成的臂是否真的一高一低。

| 查询 | 做法 | 结果 | 出处 |
|---|---|---|---|
| 同前缀对比 | 失控回复与正常回复的平均 token 损失之差 | 检索 AUROC 0.55，低于"思考长度"基线 0.88。原因是查询梯度尺度失衡，失控样本的范数约 2.8，正常样本约 22 | `runs/loop-attr-32k` |
| 同上，加逐样本单位归一化（记作 qnorm） | 每个查询样本的梯度先归一化再相减 | AUROC 升到 0.69（按长度分层 0.66–0.67，置换检验 p=0.005）；训 1 步时排序头部比 4 个匹配对照高 10.1 个百分点 [6.6, 13.9] | `runs/loop-attr-qnorm`、`runs/loop-onestep2-eval` |
| **关闭风险** | 损失取 −log Σ p(`</think>`)，求和范围是思考中每个句号之后的位置 | 12 个臂上预测与实测的秩相关 0.95；直接检验：头部臂 96.2%，匹配对照 81.5%，尾部臂 2.2% | `scripts/hazard_attr.py`、`runs/loop-hzstep-eval` |
| 分数函数序列和 | 不挑位置，对整段回复用轮级标签加权 | 12 臂相关 0.66，7 个未参与选择的臂上 −0.11 | `runs/loop-sf-local` |
| 蒙特卡洛优势分段探针 | 在 512 / 2048 / 4096 token 处各续写 8 次估计优势 | 12 臂相关 0.87，但同一行在两半数据上的分数相关只有 0.07 | `runs/loop-mcadv-32k` |
| 首段 REINFORCE | 用 1,224 条已有生成 | 行级可靠性 0.205，外推到 0.8 约需 1.9 万条轨迹 | `runs/loop-reinforce-32k` |
| Claude 定位关键 turn 后的对比查询 | 4 道 TB-dev 失败题 | 行级可靠性 0.04–0.17，在置换零分布之内 | `runs/keyturn-probe` |

要点：

- **通用的轮级查询能在"臂"这个群体层面排对顺序，但定位不到单行**，方差太大。手工设计的关闭风险查询之所以稳，是因为它把"这一轮是否失控"的二值结果换成了每个位置上平滑的概率。
- **多步训练的因果检验没有立住**。继续 SFT 16 步的检验里，同一份数据换随机种子，循环率就相差 27 个百分点；计入后头部减对照是 +4.0 个百分点 [−1.6, 9.7]（`runs/loop-sft-qnorm-eval`）。稳健的只有思考长度的作用：把长思考截短，循环率降 14.7 个百分点。
- **做任何训练干预都要多个种子**，单种子的差异不能信。

### 3.4 训练集和评测集差得很远

- 训练集 100% 是 SWE-smith 的改代码任务；TB-dev 里常见的命令（`ps`、`curl`、`chmod` 等）在训练集里只有 0–3 行。
- 关键 turn 探针里那几道题的知识缺口，在训练集里几乎没有对应内容（`mlflow` 0 行，`haversine` 0 行）。
- 失控循环在训练集里只有 64 行，而评测里 206 次失败中有 124 次撞了 token 上限。

所以在 TB-dev 上做"哪条训练数据教会了这个错误"的归因，多数情况下训练集里本来就没有答案。**建议把评测集换成 SWE-smith 的留出任务**（Harbor 上游有 `swesmith` 适配器，只支持 Python 实例，用 pytest 判分）。这件事**尚未决定**，本地也还没有这个适配器，训练行与 SWE-smith 实例 id 的对应关系需要自己建。

### 3.5 012 里的关键 turn RL（12-09 至 12-11）

这部分是 013 的前身，对象仍是 OpenThinkerAgent-8B 和 TB-dev。

- **打分**：定位会话直接给 24 个重采样回复打通过概率，组内 AUC 0.669，优于先写判分规则再判（0.558）（`runs/keyturn-v3-eval`）。改 prompt 没有可测的提升（测试集上 v4 减 v1 的相关系数 +0.016）（`runs/keyturn-d0-prompt-iter`）。
- **单步 GRPO**：15 个训练前缀上，基座 0.429，真实结局奖励 0.479，打分奖励 0.500，区间都跨零或贴零（`runs/keyturn-grpo-eval`）。
- **从头评测**：各种离线 RL 变体在训练任务上涨 5–9 个百分点，在 9 个留出任务上反而比基座低 8–11 个百分点（基座 0.382，修正目标函数的轨迹级 GRPO 0.271，只用通过轨迹做 SFT 0.278）（`runs/keyturn-offline-fix`，区间见其 `result.json`）。

## 4. 关键 turn 定位 v6

本节的路径都相对 `keyturn-v6/`。

### 4.1 流程

目标场景：每个任务只有一条失败的日志轨迹，没有环境。

1. **定位**：把整条轨迹渲染成文本交给 GPT-6.2 Sol（每条轨迹一个新会话），输出一个关键 turn K，或者弃权。
2. **重采样**：策略模型从 K 之前的原样前缀重新生成 8 个回复。
3. **打分**：另一个会话看轨迹和 8 个回复，估计每个回复之后通过的概率（`prompts/score-v5.md`）。
4. **训练**：只在 K 这一轮上做 RL，分数高于组均值的回复被加强。

对象是 013 的 100 条失败轨迹（基座 Qwen3.5-4B，TMax-13K 任务）。**现行默认是定位 v5**，v6 是 12-17 做的一次改版测试。

### 4.2 v6 改了什么

v5 只把"留下未满足要求"的决策当作失败原因，所以耗尽时间、上下文或 turn 数的回复（例如思考跑到上限）从不被选为关键 turn。v6 的改动：

- **prompt**：故障分成 `requirement` 和 `budget` 两类。`budget` 故障要同时满足三条才算阻断：轨迹因耗尽而结束且工作没做完；故障之前剩余预算够做完；故障之后不够。此前已有会导致失败的实现缺陷时不算阻断。与 v5 的差别可以直接 diff `prompts/localize-v5.md` 和 `localize-v6.md`。
- **渲染**（`scripts/keyturn.py` 的 `render(cost=True)`）：每个 turn 的标题多出该回复的实际生成 token 数和耗时。这同时纠正了旧渲染的两处失实，见 6.2。旧渲染仍是默认值，v5 的结果可以原样复现。

设计过程中 GPT-6.3 Astra 评审了两轮，意见和采纳情况在 `review/` 和 `runs/keyturn-6/run.json` 的 `astra_review` 里。

### 4.3 测试结果（`runs/keyturn-6`，122 次调用，无拒答无失败）

| | v5 | v6 |
|---|---|---|
| 给出关键 turn（共 100 条） | 81 | 87 |
| 进入训练集 | 59 | 64 |
| 关键 turn 是预算类 | 0 | 6 |
| 命中事后审计的主因 turn（71 条有主因） | 46 | 48 |
| 重复定位结果相同 | 30 / 30 | 18 / 22（另一组更难的轨迹，不能直接比） |

- **防护有效**：以提交结束的 49 条里没有预算类关键 turn；事先点名的 4 条容易错归的轨迹都没有被错归。
- **在失控回复上收效很小**：有失控回复的 14 条轨迹里，只有 1 条（ep059）稳定地把关键 turn 放在失控回复上，而那道题的测试文件本身有语法错误；1 条两次定位不一致（ep041）；1 条选错了（ep098 选了只剩 7,577 个上下文 token 的末轮）。其余的要么此前已有致命的实现缺陷（7 条），要么没有证据表明省下预算就能做完（4 条）。
- **副作用**：与预算无关的 86 条里有 9 条的关键 turn 变了，事先定的上限是 5 条。

逐条结果在 `keyturn-6-result.txt`，事先写下的 9 项检验和各自的结果在 `runs/keyturn-6/run.json` 的 `expectations` 和 `checks_outcome`，每条轨迹的定位输出在 `keyturn/keyturn-6/localize/p0/`（第二次定位在 `p1/`）。

### 4.4 是否采纳 v6：未决

整理者的建议是**渲染修正保留，定位 prompt 暂时留在 v5**，理由是 v6 要解决的问题基本没解决，还动了不该动的轨迹。这只是建议，项目负责人没有做过决定。支持采纳的一面是对审计主因的命中略好（48 对 46），且训练集多了 5 条。

如果要继续推进预算类关键 turn，建议的顺序：

1. 跑一次"v5 prompt + 新渲染"，把 prompt 和渲染的作用分开（这次是一起改的）。
2. 给 v6 补一条规则：预算几乎耗尽的末轮不能盖过更早的方案缺陷。
3. 打分侧让评分者看到每个回复的实际 token 数和耗时。现在打分看不到开销，所以即使定位到了失控回复，8 个重采样回复也分不出高低。另外同一前缀重采样时失控很少重现（此前 24 个里 1 个）。

### 4.5 怎么运行

`scripts/` 是复制品，**运行要在 `013-tmax-keyturn` 目录里做**，因为渲染要读原始轨迹。

```bash
cd /mnt/cvlab/scratch/cvlab/home/shuli/data-rsi/013-tmax-keyturn
# 1. 先写 runs/<运行>/run.json，parameters 里至少要有：
#    episodes（"all" 或轨迹 id 列表）、localize_prompt（如 "localize-v6"）、
#    render（"cost" 表示新渲染，不写则是旧渲染）、model、localize_repeat（要重复定位的轨迹）
python3 scripts/kt5.py localize <运行> 8          # 8 是并发数；失败的条目再跑一次命令即重试
python3 scripts/kt6_compare.py <运行> keyturn-5   # 与 v5 对照，写 runs/<运行>/result.json 和 result.txt
```

需要本机装有 `codex` 命令行（测试时是 0.177.4）并能访问 `gpt-6.2-sol`。100 条轨迹定位一遍约 4M tokens、半小时左右。

## 5. 运行环境和外部依赖

- **计算**：GPU 作业全部走 RunAI，命名空间 `runai-cvlab-shuli`，用到 H200 和 B300 两种节点。跳板机只做轻量控制。
- **索引与查询必须在同一种 GPU 上算**：B300 索引对应 Torch 2.13.0+cu130，H200 索引对应 Torch 2.8.0+cu128，跨了就对不上。脚本里用 `require_cuda_profile` 检查，配置在 `attribution/configs/attribution-compatibility.json`。
- **镜像**：三个，都在 `registry.rcp.epfl.ch/shuli/` 下并按 digest 固定（`ota-resample-worker`、`data-rsi-sft`、`ota-eval-native-all`），需要这个 registry 项目的拉取权限。
- **凭据**：脚本引用了一个 kubeconfig 的路径，文件本身不在仓库里，接手的人要用自己的 RunAI 凭据并改路径。
- **路径**：012 的脚本和配置里写死了 `/scratch/cvlab/home/shuli/data-rsi/012-lorif-agent-audit`（189 处），还引用了 002、004 和 `qwen_math_fd_reliability_20261108` 三个目录。013 的关键 turn 脚本没有写死路径。
- **实验看板**：在仓库外的同级目录 `experiment-board`，是本机回环地址上的服务。工作区规则（根目录 `AGENTS.md`）要求每个实验先登记 `run.json` 再启动，并通过看板接口核验。

## 6. 已知的坑

### 6.1 记录

- **`run.json` 的 `status` 不可信**：012 有 162 个运行还写着 `planned`，其中 151 个实际已完成。以 `attribution/RUNS.md` 为准。另有 3 个运行的状态文件停在运行中，对应的作业早已不存在。
- **`attribution/INDEX.md` 和 `PLAN.md` 是 12-02 的状态**，只讲索引构建和最初的计划，没有覆盖之后的任何一条线。
- `experiment.json` 里有两个报告链接指向 claude.ai 的 artifact，没有被分享的人打不开。

### 6.2 数据和模型行为

- **判断回复是否被截断要看 token 数，不能看 `finish_reason`**。在工具调用中途被截断的回复，服务端报的是 `tool_calls` 且参数为空，harness 会执行一条空命令。013 的 100 条轨迹里有 30 个这样的回复，旧渲染只显示成空命令。另有 6 个末轮回复是因为上下文满了才截断，旧渲染却写成"撞了 16,384 输出上限"。
- **思考长度是强混淆因素**：在失控循环上，"思考有多长"这个基线的 AUROC（0.88）高于任何归因分数。评估检索效果时要按长度分层。
- **用 32K 修补索引**：原训练把超过 32K token 的轨迹截断了，没修补的索引里有 1,879 行包含模型实际没学过的内容。
- **Claude 的 Sonnet 5.5 和 Opus 5.5 对 013 的轨迹输入一律拒答**（各版本 prompt 都试过）。遇到拒答记录一次即可，不要换措辞重试。012 的 TB-dev 轨迹没有这个问题。

### 6.3 基础设施

- **TB 类评测的判分要联网下载依赖**（每次约 50 MB）。网络慢时判分超时会成片出现，分数被拉低。启动前先测网速，超时变多就停掉换一个运行 id 重跑。
- **共享存储的配额接近用满**（快照日已用 94%）。配额一满，所有写入都会失败，大批量运行前先试写一个小文件。
- **不要从本目录的副本运行 012 的脚本**：路径写死指向 012，会直接读写原目录。

## 7. 未决事项

1. 归因项目的评测集是否换成 SWE-smith 留出任务（3.4 节）。
2. 关键 turn 定位是否采纳 v6，以及打分侧是否加上开销信息（4.4 节）。
3. 通用的轮级查询怎么降方差到能定位单行。目前只有手工设计的关闭风险查询做得到，它不能直接搬到别的行为上。
4. 012 和 013 的原目录提交到 Git。013 的 `third_party/` 下有 4 个嵌套的 Git 检出，提交前要先加忽略规则并记下各自的 commit。
