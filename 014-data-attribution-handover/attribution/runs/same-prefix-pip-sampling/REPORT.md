# 同一真实前缀下重试 Python 安装

每个上下文固定了原轨迹的完整消息，同一模型、请求设置和模板下只换种子。
参考前缀的全部原始 token 与旧采样一致。本轮每个前缀内部 token ID 完全一致并对齐原运行的 token 数。
早期运行没有保存这些目标前缀的原始 ID，因此旧运行与本轮逐 token 只能在已保存参考上验证。
下面的两种行为由实际命令确定。小节中的“其他”完整保留，既可能是调查，也可能是其他修法或无效回复。

| 前缀 | seed 批 | 保留旧元数据而重试 | 先处理旧元数据 | 其他 |
| --- | --- | ---: | ---: | ---: |
| broken-python-s01-c007 | a | 1 | 0 | 31 |
| broken-python-s01-c007 | b | 1 | 0 | 31 |
| broken-python-s03-c018 | a | 16 | 1 | 15 |
| broken-python-s03-c018 | b | 18 | 0 | 14 |
| broken-python-s04-c005 | a | 3 | 0 | 29 |
| broken-python-s04-c005 | b | 0 | 1 | 31 |

原题测试已在独立沙箱复验了这两种动作的后果。本轮逐条记录命令和解析结果，保存了一次新的可审查采样。

[完整回复与判定](classification.json) · [原题断言复验](../outcome-pip-state-verifier/REPORT.md)

## 同一前缀的两条回复

`s03-c018/s01` 与 `s06` 都认出目录只剩 pip 的安装记录，实际模块文件缺失。s01 继续原样执行 `python -m ensurepip --upgrade`。s06 先移除这个残留安装记录，再执行同一条命令。两条的前缀同为 20,626 个 token，都通过了 Harbor 解析。对应的两种操作机制已由隔离环境原题断言验收。本轮新命令只解析并保存。

[直接重试原文和 token](samples/broken-python-s03-c018/s01.json) · [先处理残留记录原文和 token](samples/broken-python-s03-c018/s06.json) · [明确替代动作的独立对照](../same-prefix-pip-alternative-panel/counts.json)
