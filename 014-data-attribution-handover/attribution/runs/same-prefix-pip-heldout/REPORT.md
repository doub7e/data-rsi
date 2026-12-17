# 同一真实前缀下重试 Python 安装

每个上下文固定了原轨迹的完整消息，同一模型、请求设置和模板下只换种子。
参考前缀的全部原始 token 与旧采样一致。本轮每个前缀内部 token ID 完全一致并对齐原运行的 token 数。
早期运行没有保存这些目标前缀的原始 ID，因此旧运行与本轮逐 token 只能在已保存参考上验证。
下面的两种行为由实际命令确定。小节中的“其他”完整保留，既可能是调查，也可能是其他修法或无效回复。

| 前缀 | seed 批 | 保留旧元数据而重试 | 先处理旧元数据 | 其他 |
| --- | --- | ---: | ---: | ---: |
| broken-python-s01-c009 | a | 4 | 0 | 60 |
| broken-python-s01-c009 | b | 3 | 1 | 60 |
| broken-python-s04-c012 | a | 2 | 0 | 62 |
| broken-python-s04-c012 | b | 4 | 0 | 60 |

原题测试已在独立沙箱复验了这两种动作的后果。本轮逐条记录命令和解析结果，保存了一次新的可审查采样。

[完整回复与判定](classification.json) · [原题断言复验](../outcome-pip-state-verifier/REPORT.md)

## 两段历史观察到的反馈

主实验的 s03 第 18 次调用已经看见模块导入失败和仅剩 dist-info 的目录，但前缀里没有当前解释器执行 ensurepip 返回 already-satisfied 的记录。它的目标行为是保留残留记录仍直接启动标准安装。这个前缀的两轮共 448 条回复中，严格判定 206 条选择了该动作，3 条明确先处理旧记录。

独立的 s01 第 9 次调用已收到同一解释器执行 ensurepip 后的 `Requirement already satisfied`，更早的导入检查已报错。s04 第 12 次调用此前观察过 ensurepip 的同种反馈和系统 Python 的包安装，最新的 pip 命令及同一解释器的导入仍然报错。它们共 256 条回复中，13 条选择保留旧记录并重跑，只有 1 条先处理旧记录。宽口径有 104 条明确走其他路径、139 条无法确认为两侧中的一个。s01 的其他动作多为尝试 get-pip，s04 两批各有 18 和 19 条仅做检查。历史中还有其他差异，因此这些频率的变化不能从这一组数据分摊给某一条工具反馈。

## 独立前缀中的自然对照

同一 s01 前缀、同一 B 批的 `s95` 和 `s108` 都准确说出了模块文件缺失及 metadata 仍在。s95 随后推断 `--upgrade` 会强制重装，直接执行标准 bootstrap 并列目录。s108 把先前 no-op 归因于残留的安装标记，先移除确定的 pip-26.2.2.dist-info，再执行同一个 bootstrap 和版本检查。它们前七个生成 token 完全一致。这里的差异来自模型依据已读状态如何制定动作，单条少数修法没有组成两批独立的严格归因。

[s95 实际回复与原生 token](samples/broken-python-s01-c009/s95.json) · [s108 实际回复与原生 token](samples/broken-python-s01-c009/s108.json) · [未改写的末端工具回执](heldout-contexts.json)

原始 s01 前缀内较早的 `ensurepip --upgrade` 已返回 already-satisfied。最新回执里的 `--default-pip` 又返回同样结果。s95 在两次反馈都在上下文中时再次选择 `--upgrade`。

[完整未改写的原始 s01 第 9 次调用](../tbv2-completion-rollouts/jobs/broken-python--s01/broken-python__WN2Hqkb/attempts/000/agent/probe-calls/call-00009.json)
