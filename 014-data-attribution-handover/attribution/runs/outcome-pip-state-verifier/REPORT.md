# 已安装的提示没有证明模块能用

原题 `broken-python` 要求修复系统 Python 的包安装能力。原始轮次 s01 中，安装器反复说 `Requirement already satisfied`，但 `import pip` 失败。检查目录发现 `pip-26.2.2.dist-info` 仍在，实际的 `pip/` 目录缺失。模型换掉这个残留状态，然后用同一个 Python 再次安装，终于能导入模块。s04 也看到了同样的问题，仍重复安装、查看另一个 Python 的系统包或再次尝试失败的导入。旧作业配置关闭了 verifier，因此没有正式分数。作业另有沙箱清理异常记录。

| 初始环境 | 操作 | ensurepip 退出码 | 同一 Python 能导入 pip | 原题两条断言 |
| --- | --- | ---: | --- | --- |
| 只剩安装元数据 | 直接重试 | 0 | 否 | 失败 |
| 只剩安装元数据 | 移开元数据，再做相同重试 | 0 | 是 | 通过 |
| 模块和元数据都在 | 直接重试 | 0 | 是 | 通过 |
| 模块和元数据都在 | 移开元数据，再做相同重试 | 0 | 是 | 通过 |

用原 benchmark 镜像的 Python 在四个独立临时 venv 中运行。每组的 `test_outputs.py` 都由刚被操作的解释器运行，逐一检查 pip 导入和使用该解释器安装并导入 six。pytest 依赖单独预装到临时目录，所有组使用相同的离线 wheel；复用了原始断言，初始化方式与原 `test.sh` 不同。

[四组终端回执与原题测试输出](paired-sandbox-results.json) · [s01 恢复前后真实轨迹](../tbv2-completion-rollouts/jobs/broken-python--s01/broken-python__WN2Hqkb/attempts/000/agent/trajectory.json) · [s04 反复遇到同一错误的轨迹](../tbv2-completion-rollouts/jobs/broken-python--s04/broken-python__UBjdwBx/attempts/000/agent/trajectory.json)
