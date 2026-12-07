# Neural Flow Studio 项目规则

本机神经网络可视化训练、推理、追踪与模块封装工作台（FastAPI + PyTorch + React Flow + macOS 桌面封装）。

> 全局协作约定与工程准则已由 Antigravity 全局插件提供；本文件仅维护本项目入口、保护红线与验收命令。

## 关键入口

- 运行与能力说明：`README.md`
- 架构与契约：`ARCHITECTURE.md`、`docs/CONTRACT.md`、`docs/技术方案.md`
- 桌面构建与发布：`DEPLOYMENT.md`、`scripts/build_macos.py`、`scripts/audit_bundle.py`
- 跨会话交接：`.project/CURRENT.md`

## 项目专属约束

- **安全与隔离红线**：保留输入路径穿越防护（`graph.py:_path_ok` / `contained_path`）、自定义代码模块显式信任确认、项目保存 `409` 冲突检测与项目级数据/权重隔离。
- **资产保护**：不动用户正式项目数据（`~/Library/Application Support/Neural Flow Studio/studio`）、模型文件与未获重建授权的 `/Applications/Neural Flow Studio.app`。
- **源码正则测试注意**：`frontend/src/classification.test.mjs` 对 `Workspace.tsx` 分类同步/初始状态关键行有源码断言，改动前端后务必执行全套前端单测与构建。

## 运行与验收命令

```bash
# 后端单元测试（使用项目构建虚拟环境）
.build-venv/bin/python -m pytest -q tests

# 前端单元测试与生产构建
cd frontend && node --test src/classification.test.mjs src/themeStore.test.mjs && npm run build
```
