# 异步投递遗漏的官方验收与进程内验证

每格独立无共享盘 CPU 沙箱。直接观测在未启动后台 worker 的进程中完成，然后另行启动服务执行原题全部 11 个断言。

|源提交|状态路由正确|等待入队|ID 已登记|ID 已入队|未等待警告|通过|奖励|
|---|---|---|---|---|---|---|---|
|4|False|False|True|False|True|2/11|0|
|4|False|True|True|True|False|2/11|0|
|4|True|False|True|False|True|6/11|0|
|4|True|True|True|True|False|11/11|1|
|3|True|False|True|False|False|6/11|0|
|3|True|True|True|True|False|11/11|1|
