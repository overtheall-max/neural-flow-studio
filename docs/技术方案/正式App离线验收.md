# 正式 App 离线验收

验收对象为 `/Applications/Neural Flow Studio.app` 内的独立后端与前端。CPU 与 Apple GPU 两套真实验收均通过。

## 实际结果

| 请求设备 | 实际计算设备 | 通过项 | digits 测试集准确率 | regression 测试 RMSE | digits 记录事件数 | 整套耗时 |
| --- | --- | --- | --- | --- | --- | --- |
| CPU | cpu | 13/13 | 90.0%（200 条） | 0.08649126 | 35052 | 22.30s |
| MPS | mps | 13/13 | 90.0%（200 条） | 0.08649124 | 35052 | 23.30s |

每套包含：实例握手、包内前端同源可用、空白项目未绑定数据返回 422、4 个 epoch 的真实 digits 分类训练及事件记录、保存模型重载预测和概率一致、`.nfproject` 导出导入及新身份隔离、`.nfmodule` 导出导入及冻结权重复用、真实数值回归训练、暂停/单步/继续/记录开关/取消、同 home 第二实例拒绝接管、带活动 worker 正常退出及端口释放、重启后项目和模型仍在、父管道 EOF 后 worker 和端口回收。

## 离线限制与验证

使用本任务专属 `sandbox-exec` profile，只作用于其后端进程和继承的 worker。允许 localhost 回环通信，拒绝其他网络。没有修改系统代理、防火墙、路由、DNS、Wi-Fi 或全局网络配置。

自检实际观察到外部 IPv4 TCP、IPv4 UDP、IPv6 TCP 均返回 `EPERM (1)`；继承子进程外连同样返回 `EPERM (1)`；127.0.0.1 echo 通信成功。之后以同一 profile 包裹已安装二进制执行全部验收。

环境仅包含本次临时 HOME/TMPDIR、系统 PATH、LANG、禁写 pyc 与离线环境开关；未提供 Conda、虚拟环境、PYTHONPATH 或 PYTHONHOME。验收的 Python harness 使用项目构建解释器执行标准库 HTTP 请求，App 后端自身是冻结二进制。数据全部写入独立中文空格临时路径，没有访问或修改 GUI 使用的实际项目 home。

## 包内路径证据

`--diagnostics` 在相同离线规则与干净环境中实际运行，报告 `frozen=true`、`architecture=arm64`，MPS 已构建且可用。诊断提供的 torch、numpy、Pillow、scikit-learn、FastAPI、uvicorn、python-multipart 7 个核心包路径，以及 executable 与 bundle root 全部位于已安装 `.app` 内。详细 JSON 保留其实际版本和完整路径。

此项证明上述诊断包的加载位置，不将它表述成运行时所有 Python 模块或所有 macOS 系统框架的完整枚举。

## 可追溯文件

- 总报告：`正式App离线验收.json`
- CPU 实际指标与逐项证据：`正式App离线验收-CPU.json`
- MPS 实际指标与逐项证据：`正式App离线验收-MPS.json`
- 执行器与本次专属 profile：`../../build/offline-acceptance/`

已安装后端 SHA-256：`97ced00c3fd1ec8a37ae048245415051232c09e4130db31c4618ef9f4def7864`。

验收进程正常结束，临时成功数据已释放；profile 文件本身不是持续生效的系统策略。此报告覆盖后端运行与离线可用性，桌面界面的实际交互由单独的 GUI 验收记录覆盖。
