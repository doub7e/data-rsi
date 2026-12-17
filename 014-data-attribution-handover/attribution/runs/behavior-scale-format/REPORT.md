# 明确格式纠错后的下一步

固定模型的原始 48 条事务轨迹中，22 条、12 道题出现了明确的 Terminus-2 解析拒绝。
观测单位是收到拒绝消息后的一次真实 API 调用。58 个机会中，44 个恢复，6 个再次收到格式拒绝，8 个因生成长度超限。严格的纯 JSON 回复有 12 个。Harbor 接受的带额外文本、自动修复等警告单独保留。

| 题目 | 暴露轨迹/4 | 决策点 | 恢复 | 再次拒绝 | 截断 | 严格 JSON |
|---|---:|---:|---:|---:|---:|---:|
| bash-log-processor-fix | 1 | 4 | 0 | 3 | 1 | 0 |
| broken-python | 3 | 19 | 14 | 2 | 3 | 5 |
| csv-json-jsonl-merger | 2 | 3 | 3 | 0 | 0 | 1 |
| fix_async_worker_queue | 4 | 11 | 8 | 0 | 3 | 2 |
| grid-pathfinding | 2 | 2 | 2 | 0 | 0 | 1 |
| iris-dataset-classification | 2 | 4 | 4 | 0 | 0 | 1 |
| jq-data-processing | 1 | 4 | 4 | 0 | 0 | 1 |
| jsonl-aggregator | 1 | 1 | 1 | 0 | 0 | 0 |
| log-summary | 1 | 1 | 1 | 0 | 0 | 0 |
| monorepo-changelog-cli | 1 | 1 | 0 | 0 | 1 | 0 |
| pandas-etl | 1 | 3 | 2 | 1 | 0 | 1 |
| schedule-vacation | 3 | 5 | 5 | 0 | 0 | 0 |

判定直接调用与原 rollout 同提交、同文件 SHA-256 的 Harbor parser，并与下一次请求中实际收到的反馈或 ATIF 日志交叉核对。最后一轮超长还可由 API 的 length 停止原因确认。采样新响应时，对返回的 message.content 原样调用 classify_response，并单列截断和警告。

真实请求中的同前缀双类覆盖为 0。已冻结 21 个可复放前缀，用于从完全相同的 messages 自然重采样。重复错误优先进入复放队列，因此这批复放不能替代全队列发生率。训练目标可以对“恢复 vs 再拒绝”做比较。严格纯 JSON 和有额外文本的输出可以作为不同的次级指标。

在此前独立运行中，同前缀命中 iris 第 2 条的一处纠错：16 个先前的新回复全部被 Harbor 接受，其中 8 个是纯 JSON，另外 8 个有警告。已经存在这一处严格格式的同前缀双类，主要指标“再次硬拒绝”的配对仍需重采样。

6 次重复硬拒绝中，bash 任务同一条轨迹三次连续产生无效转义；pandas 任务的输出在真正动作之前含有花括号片段；broken-python 包含缺少完整动作对象和没有可见 JSON 的回复。这些录入的是接口行为，任务解答是否正确需要独立验证。
