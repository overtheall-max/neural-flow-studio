# Neural Flow Studio 桌面外壳

Electron 44.10.0、electron-builder 26.18.0，按 package-lock.json 安装。界面和后端均从 App 内 Resources 读取，用户运行无需 Python、Node 或 Terminal。

## 构建接口

父级构建脚本应先准备：

- `../frontend/dist/index.html` 及其构建资源。
- `../build/backend/neural-studio-backend/neural-studio-backend` 及完整 onedir 目录。
- `assets/icon.icns`（已提供）；重建用 `swift generate-icon.swift assets`，再 `iconutil -c icns -o assets/icon.icns assets/icon.iconset`。

在本目录运行 `npm ci`、`npm run pack` 或 `npm run dist`。输出位于父目录 `release/`。当前配置面向本机 arm64；正式 Developer ID 签名/公证未配置。

## 后端协议

主进程创建单实例锁后，以参数数组启动包内后端：

```
--serve --home <userData>/studio --frontend <Resources>/frontend/dist --instance <UUID>
```

只有来自该子进程 stdout、且 instance_id 与本次 UUID 一致的 ready JSON 才能指定窗口 origin。日志走 stderr。后端 stdin 接收 `shutdown\n`；主进程关闭控制管道后等待最多 30 秒，再仅对该子进程创建的进程组 TERM / KILL 并等到退出。

生产包不读取 NFS_BACKEND_EXECUTABLE/NFS_BACKEND_ARGS/NFS_FRONTEND_DIR 路径覆盖。开发态可用这些变量指定已准备的后端；开发测试另可使用 NFS_USER_DATA_DIR 隔离数据。包内运行环境会清除外部 Python、Conda 和动态库注入路径。

## 数据与桌面行为

- 默认项目目录：`~/Library/Application Support/Neural Flow Studio/studio`。
- 日志由 Electron `app.getPath('logs')` 决定，菜单提供入口。
- 关闭窗口或 Cmd+Q 先要求前端完成保存；保存失败取消退出。活动计算需用户在原生对话框确认取消。
- 服务异常时保留现有画布；重启握手成功后通过有限 IPC 更新 API origin，避免刷新而丢失画布。
- 项目、模块、结果和生成代码下载由 Electron 原生“另存为”处理。
- 渲染器启用 sandbox/contextIsolation，关闭 Node 集成；IPC 仅允许当前主窗口主框架。

## 验证边界

`npm test` 验证就绪握手、运行环境隔离、真实子进程控制管道关闭、缺失可执行文件失败。前端 TypeScript/Vite 构建另外执行。上述检查不替代成品 App 的界面、原生保存对话框、真实训练与进程退出验收。
