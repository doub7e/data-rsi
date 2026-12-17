# 固定训练 turn 删除 await 的定点干预

同一轮原始前缀和训练模板，重新求原文、去掉 await、保存语法树的括号改写的梯度。曲率从同一份 H200 原始训练索引重新拟合，所有选择都未读取分数。训练命令均未执行。

|真实测试 query（正端为未投递）|删除后上升|相对括号对照上升|删除中位差|括号中位差|
|---|---:|---:|---:|---:|
|action__discard_vs_await__mean|10/11|10/11|2.236|-2.439|
|action__unrelated_vs_await__mean|7/11|9/11|4.354|0.982|
|action__discard_vs_nowait__mean|2/11|5/11|-0.639|-0.627|
|action__discard_vs_schedule__mean|2/11|5/11|-4.769|-1.612|
|full__discard_vs_await__mean|10/11|10/11|0.013|-0.014|

[各训练样本分数与原始分数复算](score-changes.json) · [盲选表达式](selection.json)

一个具体例子为训练 turn 16162。它在同一个测试脚本中定义并等待 failing_function；删掉 await 会使该行只创建协程，不执行函数。实际训练程序未运行；这是依据 Python 对 async def 的语义作出的受控改写。自然 query 的原文得分 −5.742、删除后 +1.360、括号对照 −10.402。另一个 turn 16775 是反例，原文 await test_add_method() 得 +1.040，删除后 −0.718。11 个样本中 6 个等待 sleep、5 个等待同脚本测试函数；不含已观察到的现成 Queue.put 错误训练行。对照 query 改用同样完成投递的 put_nowait 或 create_task 后，只有 2/11 个删除分数上升，表明大部分效果依赖具体语法差分。
