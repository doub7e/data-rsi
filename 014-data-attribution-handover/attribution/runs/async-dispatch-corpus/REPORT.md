# 训练数据中的异步投递

只分析助手命令中可解析成 Python 模块的 heredoc 或 python -c 参数。写入文件的程序和实际调用的程序都可能携带该语法；Python 带文件行号的真实 RuntimeWarning 单列。

|样本池|分类|匹配 turn|源行|
|---|---|---:|---:|
|all|discarded|0|0|
|all|awaited|40|22|
|all|warning|16|10|
|all|discarded_warning|0|0|
|all|queue_discarded|0|0|
|h200|discarded|0|0|
|h200|awaited|33|17|
|h200|warning|8|6|
|h200|discarded_warning|0|0|
|h200|queue_discarded|0|0|

## 真实警告的来源

逐条读完 16 个 turn。H200 的 8 个 turn 分布在 6 个源行。另有 8 个警告 turn 来自仅在 B300 留出来源中的 4 个源行。所有真实警告均由实际测试或程序调用暴露，能确认这些警告发生，不能普遍归因于助手写下与基准相同的直接丢弃语句。

训练行 923（turn 18844）定义含异步 _checkout 的 mock，检查上下文管理器能否正确初始化；成功提示后却收到协程未等待警告。测试的直接目标是初始化。训练行 3661 在复现同步异常处理器误用 async 回调；其中一轮修改源码，先调用 handler(matched)，发现其返回协程便抛 TypeError，却未清理这个协程。运行日志确实再次发出警告。这里明确拒绝异步回调是原题要求，不能解读为训练示范推荐悄悄丢掉投递。其余记录中有显式 await 后库内仍发警告、故意测试无效参数的反例。

[十个来源的逐项核查](source-review.json) · [警告、代码行与终端反馈](warning-excerpts.json)
