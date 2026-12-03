# 离线 GUI 测试方法核查

本记录只总结上一轮离线方法调查；当前原始 43 项需求实施不再执行系统网络或电源动作。

## 已取得的证据

已安装 App 的后端在进程专属 sandbox-exec 下完成 CPU/MPS 各 13 项验收，详情见正式App离线验收.json；该证据不等于整个 Electron App 所有进程断网。

整 Electron 外包 sandbox-exec 出现 SingletonSocket 与 Chromium sandbox 初始化错误。独立无 GUI 探针进一步将外层限制收窄到非 localhost 的 IP 出站，保留全部本机 IPC；内层仅使用 `(allow default)` 执行 `/usr/bin/true`，仍退出 71，错误为 `sandbox-exec: sandbox_apply: Operation not permitted`。因此，放宽 Unix socket 不能解决本机嵌套 Seatbelt 限制，已停止该路线，没有关闭 Chromium sandbox。

## 替代办法及边界

Electron 44.10.0 本机类型声明支持 session.webRequest.onBeforeRequest、session.enableNetworkEmulation 和主进程 inspector。可在主进程入口暂停后，以临时监听器禁止非 localhost 的 HTTP/HTTPS/WebSocket 请求，再禁缓存冷加载并验证 GUI。外部请求须有明确的 cancel 事件和 ERR_BLOCKED_BY_CLIENT；本机 health 成功作为正对照。这只能称为 GUI 会话的外部请求受限验收，不覆盖 Node 原生 fetch、Python、其他 session、原生套接字等所有进程。

enableNetworkEmulation({offline:true}) 没有 localhost 白名单参数，不能直接假定保留本项目依赖的本机 HTTP；它仍然只是 session 模拟。临时进程代理同样不覆盖所有套接字，不能冒充操作系统断网。

主控另行负责过往任务书 A6 的短时真实网络断开与恢复看护；此子智能体不执行网络动作。实际物理/虚拟接口、断开结果与恢复证据必须以主控当次报告为准，不能从本调查推断。

官方依据：[Electron WebRequest](https://www.electronjs.org/docs/latest/api/web-request)、[Session](https://www.electronjs.org/docs/latest/api/session)、[主进程调试](https://www.electronjs.org/docs/latest/tutorial/debugging-main-process)。
