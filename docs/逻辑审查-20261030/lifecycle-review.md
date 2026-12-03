# 运行生命周期逻辑审查

2026-10-30；仅审查，未修改产品源码或既有测试。审查对象为当前源码，不把本轮结果扩大为已安装 App 的原生 UI 验收。所有复现使用独立临时 home；没有操作正式 App、Wi-Fi、电源或 caffeinate。

## 已证实问题

### LC-01 · P2 · 取消后的部分输出未登记到运行结果，历史无法直接查看

操作路径：训练 → 暂停 → 执行批次 → 取消 → 查看分类结果/结果文件 → 重启后查看历史。

实际：真实 worker 已处理并写入 32 条分类输出，`result.json` 有 `cancelled=true` 和完整的输出文件清单；但 API 运行详情始终返回 `result=null`，分类结果为 0 条，结果文件清单只有 run.json、trace.jsonl、result.json、generated_plan.py，没有已生成的分类输出文件。重启后仍如此。原始数据没有被删除，可由熟悉目录结构的人从 result.json 找到。

预期：取消应保持 cancelled 状态，同时载入并登记已完成批次的真实部分结果，明确其不完整性；结果查询应能访问已经生成的样本输出。

原因与位置：`backend/neural_studio/runs.py:135` 收到 `run_cancelled` 后先设为 cancelled；`runs.py:255` 的分支把 cancelled 排除在 result.json 读取之外，`runs.py:258` 的结果读取只覆盖非 cancelled/failed 状态。下游 `runs.py:529` 和 `backend/neural_studio/classification.py:88` 只从 `meta.result.outputs` 查找文件。引擎实际保存部分结果的位置为 `backend/neural_studio/engine.py:845`。

证据：[lifecycle-evidence.json](lifecycle-evidence.json) 的 `cancelled_partial_results`、`restart_history`；复现脚本 [lifecycle_probe.py](lifecycle_probe.py)。

### LC-02 · P2 · 两次已接受的单步可能被合并成一个批次

操作路径：等待确认暂停 → 在 worker 下次轮询控制文件前连续提交两次单步。

实际：两次请求都 HTTP 200，均承诺指令已提交；control.json 的 step_token 为 2；真实 worker 只发出一个 `single_batch=true, step_token=2` 的恢复事件，只处理一个 16 样本批次，随后暂停。

预期：两个成功接受的单步各执行一批；或者第一条待执行期间明确拒绝第二条，不能悄悄吞掉成功指令。

原因与位置：`backend/neural_studio/runs.py:196` 仅检查当前 status=paused，随后在 `runs.py:200` 连续递增 token；`backend/neural_studio/engine.py:282` 发现更大的 token 后在 `engine.py:283` 直接把 last_step_token 跳到最新值，只允许一次执行。界面 `frontend/src/Workspace.tsx:221` 收到单步 HTTP 响应就解除 controlPending，尚未等待真实批次确认，因此并未在界面消除这个窗口。

证据：[lifecycle-evidence.json](lifecycle-evidence.json) 的 `two_accepted_steps`。为稳定复现，只对本次临时 worker 使用 SIGSTOP/SIGCONT 固定“两个请求先到、worker 后读取”的合法调度交错；不是本轮原生 UI 连点实测，不据此给出日常发生频率。

### LC-03 · P2 · 批次大小的准入检查与实际执行不一致

操作路径：把批次大小设为 2048 → 检查 → 开始训练。

实际：检查 API 返回 `valid=true`，开始 API 返回 HTTP 201；随后真实 worker 立即失败，错误为“批次大小需要 1 到 1024 的整数”。

预期：保存、检查与执行使用同一有效范围；不支持的设置在启动前说明并拒绝。

原因与位置：`backend/neural_studio/projects.py:90` 允许 1–4096，`backend/neural_studio/engine.py:316` 只允许 1–1024。`frontend/src/Inspector.tsx:112` 的批次大小输入没有 max 限制，普通设置入口能够输入 2048。

证据：[lifecycle-evidence.json](lifecycle-evidence.json) 的 `batch_size_admission`；本轮实际用 regression 模板、epochs=1、batch_size=2048 提交检查和运行。

### LC-04 · P2 · 异常重启未从持久轨迹恢复实际末序号，导致历史提前结束

操作路径：开启记录及训练回放 → 执行时后端异常结束 → 重启 → 查看历史回放。

实际：只强制结束本次临时 sidecar 后，trace.jsonl 保留 3,144 条完整 JSON 事件，run.json.last_seq 为 886。重启正确标为 interrupted，但仍使用 886 为末序号。第一页已返回 1,000 条事件，却同时返回 `last_seq=886`、`next_after=1000`、`has_more=false`；当前界面因此结束读取，2,144 条已持久化事件不展示。手动请求第二页能读取第 1001–2000 条，证明并非实际数据缺失。`partial=true` 虽真实提示中断，但不能纠正错误的分页终点。

预期：重启时以可解析的持久轨迹恢复最后事件序号/实际记录计数；历史分页应完整提供已落盘事件，并单独说明中断和未落盘区间。

原因与位置：`backend/neural_studio/runs.py:311` 的恢复逻辑只修改运行状态，未扫描 trace 尾部；`runs.py:514` 把陈旧的 meta.last_seq 交给 `event_page`，后者在 `runs.py:63` 以该值计算 has_more。界面停止条件为 `frontend/src/Workspace.tsx:189`。

证据：[crash-history-evidence.json](crash-history-evidence.json)；复现脚本 [crash_history_probe.py](crash_history_probe.py)。SIGKILL 只作用于本脚本独立启动的临时 sidecar，随后清理其拥有的进程组，没有结束用户进程。

## 已验证正常的路径

| 路径 | 本轮验证与证据 |
| --- | --- |
| 开始与并发准入 | 同项目第二次开始 HTTP 409；第二独立项目 HTTP 201；第三独立项目 HTTP 409；桌面状态报告 2 个活动任务。见 lifecycle-evidence.json。 |
| 暂停、一次单步、继续、取消 | 真实 worker 在批次安全点暂停；正常单步执行一批并重新暂停；真实 resume 后处理样本，再次 pause 成功；cancel 后子进程退出码 0。连续多单步存在 LC-02。 |
| 运行中切换记录 | 关闭→开启→关闭→开启，各次有效序号边界与落盘事件一致；499 条会话事件中持久化 249 条，文件内容精确等于 recorded=true 的事件集合，关闭区间未被补录。重启返回 partial=true。 |
| 活动任务正常退出与父管道 EOF | 真实 Node BackendProcess → Python sidecar → 训练 worker；两种关闭方式都取消活动任务、回收整个拥有的进程组、释放回环端口，重启恢复 cancelled 历史。正常 resume 分别处理 256/466 样本后再次暂停。见 sidecar-lifecycle-evidence.json。 |
| 数据目录互斥与就绪握手 | tests/test_desktop_backend.py 两个真实 HTTP 用例验证 ready 身份、127.0.0.1 地址、同 home 第二服务拒绝接管、shutdown/EOF 与端口释放。 |
| 强制回收 | 既有定向测试使用本次测试拥有的忽略 SIGTERM 子进程，验证超时 SIGKILL、wait 回收及 interrupted 状态；退出后禁止新增运行。 |
| Node 启动失败与控制管道 | desktop/test/backend-process.test.cjs 的 4 项通过，覆盖 ready 校验、环境清理、真实子进程管道退出、缺失 executable 失败。 |

## 执行记录与边界

- `PYTHONPATH=backend .build-venv/bin/python -B docs/逻辑审查-20261030/lifecycle_probe.py`：真实 worker 复现 3 项问题并验证并发/记录/恢复；证据已保存。
- `/opt/homebrew/bin/node docs/逻辑审查-20261030/sidecar_lifecycle_probe.cjs`：2 个实际活动任务退出/恢复场景通过。`elapsed_ms` 包括退出后再次启动和关闭，不作为单独关闭耗时。
- `PYTHONPATH=backend .build-venv/bin/python -B docs/逻辑审查-20261030/crash_history_probe.py`：异常重启分页问题实证。
- `tests/test_desktop_backend.py`：初次沙箱内 6 项通过、2 个回环 socket 测试因 `PermissionError: EPERM` 未能启动；只对这 2 项在获批执行环境重跑，结果 `2 passed, 6 deselected in 1.32s`。该权限错误不算产品缺陷。
- Node 进程测试：`4 passed`，约 166 ms。

只读检查了 desktop/main.cjs 的保存确认、活动任务确认、失败后取消退出、重启时保留画布、来源校验，以及 preload 的确认回传。此轮没有驱动真实 Electron 窗口、系统退出对话框或未保存草稿，不能把静态路径和进程测试宣称为原生 GUI 保存验收。未做真实磁盘耗尽/整机断电/Windows 目标测试，也未证明任意用户代码阻塞期间能立即暂停；执行器明确按批次安全点协作控制。
