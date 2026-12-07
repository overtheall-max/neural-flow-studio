# 当前状态

- **状态**：DEPLOYED_LOCAL（v0.3.4，已按原始需求补齐缺口并重建安装 `/Applications/Neural Flow Studio.app`）
- **当前目标**：完成工作流 2.1.0 全面重整、需求逐条对齐修复并更新正式 macOS 桌面应用
- **授权与范围**：2026-12-07 全工作区重整、需求对齐修复、桌面 App 重建及历史构建缓存清理（用户数据目录保留不动）
- **最新成果**：
  - 后端 `engine.py` / `runs.py` 新增节点与封装模块 `peak_queue_depth` / `peak_active_samples` 峰值拥挤度统计；`training_replay=False` 时仅跳过训练阶段逐样本轨迹，验证（`validation`）与测试（`test`）阶段默认保留逐样本轨迹
  - 前端 `FlowComponents.tsx` / `Inspector.tsx` / `TracePanel.tsx` / `Workspace.tsx` 实装动态耗时指针、运行后峰值拥挤度展示及 `combine` / `adapt` / `custom_algorithm` / `module` 独立 SVG 图标；同步 `README.md` 与 `DEPLOYMENT.md`
  - 全部测试通过：前端 `node --test` 23/23 + Vite 构建、桌面 `npm test` 11/11、后端 `pytest` 146/146
  - 已重建并替换 `/Applications/Neural Flow Studio.app`（`codesign --verify --deep --strict` 通过、`audit_bundle.py` 299 个 Mach-O 零外链、冻结后端实时冒烟 `FROZEN_APP_SMOKE=PASS`），并清理 `release/`（2.4 GB）与 `build/`（965 MB）旧构建缓存（需 DMG 时按 `DEPLOYMENT.md` 按需构建）
- **未决项 / 阻塞**：待用户日常打开 `/Applications/Neural Flow Studio.app` 直观体验新指针/图标与验证轨迹；待按需推送 `origin/main`
- **下一步**：按用户后续需求继续迭代
- **更新日期**：2026-12-07
