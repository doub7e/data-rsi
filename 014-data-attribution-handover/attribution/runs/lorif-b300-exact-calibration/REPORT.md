# B300 完整轨迹排序使用相同阻尼解曲率

复用 9,437 个既有完整轨迹因子，四个 query 都采用已保存的 B300 自身梯度。沿用原 rank-128 作业记录的逐层 λ。以原投影坐标、已压缩到 rank 4 的存储梯度为固定数据，重新拟合原 tail-corrected rank 128，再与同数据的 FP64 直接解比较。没有训练模型或重新生成索引。

|B300 query|原排名重放相对 L2|全库 Spearman|相对 L2（精确作分母）|正尾共同数 10/20/100|负尾共同数 10/20/100|
|---|---:|---:|---:|---|---|
| repeat rejection, full | 6.3066e-07 | 0.7195 | 2.1295 | 8 / 15 / 66 | 5 / 14 / 59 |
| warning, full | 1.7216e-06 | 0.7678 | 2.1751 | 6 / 15 / 70 | 7 / 13 / 55 |
| Python heredoc, action | 4.5398e-07 | 0.7777 | 1.7544 | 7 / 13 / 74 | 7 / 12 / 73 |
| field selection, action | 1.6774e-06 | 0.6371 | 2.1376 | 3 / 4 / 33 | 0 / 1 / 25 |

达到三个冻结门槛的 query 共 0/4。逐层直接解最大相对残差 2.41e-13。252 层四个 query 的直接解评分 421.2 秒，rank-128 评分 15.1 秒。直接解计时含重建一次训练矩阵，rank-128 的输出复用该 FP32 训练矩阵，均含 CPU/GPU 同步且不含排队。

原 B300 Pod 启动至退出为 474 秒，包含硬件与数据校验、四个 query、252 层求解及首次启动开销。GPU 完整分数与逐层时间已保存。随后该镜像在算相关系数时缺少 SciPy，已用 CPU 对完全相同的落盘数组复核并抽取原轨迹任务标题；没有重复跑 GPU。

## 两种排序各自的第一条完整原轨迹

- repeat rejection, full：原第 1 的源行 7235（# Spoiler plugin rendering issues），精确解第 1；精确第 1 的源行 7235（# Spoiler plugin rendering issues），原排名第 1。
- warning, full：原第 1 的源行 8441（AggregateError constructor creates empty error slice instead of including initial error），精确解第 1；精确第 1 的源行 8441（AggregateError constructor creates empty error slice instead of including initial error），原排名第 1。
- Python heredoc, action：原第 1 的源行 1458（PDFStream.get() method returns wrong value due to swapped parameters），精确解第 6；精确第 1 的源行 5460（Possessive adjectives not correctly identified as plural forms），原排名第 5。
- field selection, action：原第 1 的源行 5886（TextFSMRule missing __str__ method breaks string representation），精确解第 2；精确第 1 的源行 3521（# Deleting virtual keys in ConfigDict causes KeyError），原排名第 12。

这里的排序单位始终是完整轨迹。parser 查询来自旧版自然配对，并非 H200 后续扩大到 242 个回复的同名查询。前五的每一条及 9,437 条原始数值另存于文件。

[两种求解各自前五](heads.json) · [逐层数值和时间](metrics.json) · [全部排名数组](full-rankings.npz)
