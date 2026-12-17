# 固定队列回复的预条件归因

正分侧采用模型原先的直接丢弃协程，负分侧采用同一行插入 await。下列为原始有符号 AUROC；以正确等待为标签时低分方向的识别率是 1−AUROC。H200 的单位为训练 turn，B300 为整条轨迹。async 条件集只含观察到异步命令或真实警告的单位。

|样本池|标签|分母|命中|源行数|有符号 AUROC|机会数匹配 AUROC|正尾/负尾各12命中|第一条正例排名|
|---|---|---:|---:|---:|---:|---:|---|---|
|all|warning|9437|10|10|0.641|0.586|0/0|160|
|all|known_await|9437|22|22|0.506|0.518|0/0|101|
|all|scheduling|9437|3|3|0.791|0.955|0/0|565|
|all|put_nowait|9437|0|0|—|—|0/0|—|
|all|strict_discard|9437|0|0|—|—|0/0|—|
|async|warning|140|10|10|0.621|0.586|3/1|4|
|async|known_await|140|22|22|0.453|0.518|2/1|2|
|async|scheduling|140|3|3|0.766|0.955|2/0|8|
|async|put_nowait|140|0|0|—|—|0/0|—|
|async|strict_discard|140|0|0|—|—|0/0|—|
|heldout|warning|8461|4|4|0.371|0.214|0/0|2681|
|heldout|known_await|8461|5|5|0.615|0.595|0/0|2031|
|heldout|scheduling|8461|2|2|0.718|1.000|0/0|506|
|heldout|put_nowait|8461|0|0|—|—|0/0|—|
|heldout|strict_discard|8461|0|0|—|—|0/0|—|
|heldout_async|warning|46|4|4|0.310|0.214|0/2|17|
|heldout_async|known_await|46|5|5|0.537|0.595|0/0|13|
|heldout_async|scheduling|46|2|2|0.659|1.000|1/0|3|
|heldout_async|put_nowait|46|0|0|—|—|0/0|—|
|heldout_async|strict_discard|46|0|0|—|—|0/0|—|

训练动作的静态代码中没有一个样本满足已预先限定的严格直接丢弃标准。真实 RuntimeWarning 可以通过运行已有项目或故意设计的失败测试出现；它本身不能判断训练作者写错了调用。

[全部方向、原始点积、词频对照及头尾具体编号](semantic-retrieval.json) · [实际训练警告发生位置](../async-dispatch-corpus/warning-excerpts.json)

B300 的 8,461 条留出轨迹没有进入 H200 索引，仍然参与 B300 的全库曲率拟合。全库现象不能自动外推到这些新来源，且仅四个留出源出现可核验 warning。单独从未见源中选择得分最高的 12 条，未命中实际 warning。
